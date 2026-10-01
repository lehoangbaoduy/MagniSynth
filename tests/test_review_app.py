"""Smoke test for magniprep.review_app (spec MAGNI-DOM-006).

Deliberately thin: the real logic lives in review_store.py, which has
full TDD coverage (tests/test_review_store.py). This module's own risk is
almost entirely about correctly wiring store calls to HTTP verbs/paths --
one real HTTP round-trip against a bound server is enough to catch a
mismatch there without asserting on HTTP plumbing in general.
"""
import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request

import pytest

import cv2
import numpy as np

from magniprep.geometry import CropBox
from magniprep.manifest import ManifestRecord, pair_output_dir, write_manifest_json
from magniprep.review_app import _INDEX_HTML, run_server
from magniprep.review_store import compute_pair_key, read_decision_history, save_review


def _write_fixture_manifest(output_root):
    record = ManifestRecord(
        sample="Sample", low_mag=5, high_mag=10,
        low_image="Sample/5x.tif", high_image="Sample/10x/10x-1.tif",
        pair_kind="adjacent", status="skipped_low_confidence",
        crop_box=CropBox(x_min=0, y_min=0, x_max=9, y_max=9), scale=0.5,
        confidence=1.5, confidence_threshold_used=None, registration_method="direct",
        chain_hops=(), chain_intermediate_images=(), reason="below threshold",
        output_crop_path=str(output_root / "crop.tif"), run_id="run1", pipeline_version="0.1.0",
    )
    write_manifest_json([record], output_root / "Sample" / "5x_to_10x" / "manifest.json")
    return record


class TestIndexHtmlLayout:
    def test_crop_and_high_mag_images_are_laid_out_as_a_forced_two_column_grid(self):
        # Confirmed by an actual browser screenshot (Playwright): with the
        # old flex + flex-wrap layout, two DISPLAY_WIDTH=700px images plus
        # their gap exceed a normal card's content width and wrap to
        # stacked instead of side-by-side, which defeats the point of a
        # crop-vs-real-capture comparison. A grid with two explicit
        # columns forces side-by-side regardless of card width, letting
        # `img { max-width: 100% }` shrink each image to fit its column.
        assert "grid-template-columns" in _INDEX_HTML
        images_css_start = _INDEX_HTML.index(".images {")
        images_css = _INDEX_HTML[images_css_start:images_css_start + 200]
        assert "flex-wrap" not in images_css

    def test_submit_decision_gives_visible_feedback_instead_of_a_full_silent_rebuild(self):
        # Real user report: clicking Accept "does nothing" -- confirmed via
        # a live server test that the decision genuinely persists (backend
        # is correct), so the gap is entirely client-side: the old
        # submitDecision() re-fetched and fully re-rendered all ~140+
        # cards from scratch on every click with no loading state, no
        # error handling, and no highlight on the one card the operator
        # just acted on -- on a long page a badge-color change alone is
        # easy to miss entirely. Fixed by updating the clicked item in
        # place, flashing/scrolling that one card into view, and
        # surfacing a network failure instead of failing silently.
        assert "res.ok" in _INDEX_HTML  # a failed save must be detected, not ignored
        assert "flashCard" in _INDEX_HTML
        assert "data-pair-key" in _INDEX_HTML  # needed to find the acted-on card after render()
        assert "disabled = true" in _INDEX_HTML  # immediate feedback before the network round-trip

    def test_notes_required_validation_gives_visible_feedback_not_just_a_placeholder_swap(self):
        # Real user report: clicking "Manual needed" with the notes box
        # empty appeared to do nothing. Root cause: both regenBtn.onclick
        # and manualBtn.onclick's notes-required guard only changed the
        # textarea's *placeholder* text (invisible once the box has any
        # content, and easy to miss even when empty) and returned --
        # no visible error, no badge change, nothing else on the page
        # reacted. This is the same class of bug as the earlier
        # "clicking Accept does nothing" issue: the guard is working
        # exactly as designed, but gives no feedback a user would
        # actually notice. Fixed with a persistent, visibly-styled inline
        # error message and a highlighted textarea border -- assert the
        # actual mechanism exists in the served page, not just that some
        # string changed.
        assert "notes-error" in _INDEX_HTML
        assert "textarea.classList.add" in _INDEX_HTML

    def test_flash_feedback_color_matches_the_decision_just_made(self):
        # User report: the post-click flash was always green regardless of
        # which button was pressed, so Regenerate/Manual needed clicks
        # looked identical to Accept clicks at a glance. Each decision now
        # gets its own flash color (accept=green, regenerate=red,
        # manual_needed=yellow) so the operator can tell what just
        # happened without reading the badge text.
        assert "flash-accept" in _INDEX_HTML
        assert "flash-regenerate" in _INDEX_HTML
        assert "flash-manual" in _INDEX_HTML

    def test_images_have_a_fixed_css_width_so_browser_zoom_resizes_them(self):
        # Zoom changes the viewport's CSS width; images sized as a share of
        # it (100%) therefore never appear to change size. They must be
        # fixed-width columns instead, with no breakpoint that re-flows them.
        assert "repeat(2, var(--img-w" in _INDEX_HTML
        assert "--img-scale" not in _INDEX_HTML
        assert ".images { grid-template-columns: 1fr; }" not in _INDEX_HTML

    def test_images_default_to_fitting_the_window_and_a_legacy_partial_crop_still_narrows_its_frame(self):
        # Unit U: a crop written before background padding existed can still
        # have a crop_box genuinely narrower than intended_box (the missing
        # part was never written at all) -- that legacy shape still narrows
        # its frame to match, via the same partial-crop machinery. The
        # default image width fills the window once at load, and a Fit
        # button re-fits it on demand.
        for needle in ("fitImageWidth", "imgFit", "partial-crop"):
            assert needle in _INDEX_HTML, needle
        assert "img.classList.add(\"partial\")" not in _INDEX_HTML

    def test_a_legacy_out_of_frame_record_with_no_crop_describes_the_overhang_not_a_generic_message(self):
        # Code review finding: a manifest written before Unit U existed can
        # have status="out_of_frame" with no crop file at all (review_store's
        # load_review_queue deliberately keeps those in the queue). That is
        # NOT "the box doesn't overlap the frame at all" -- by definition an
        # out_of_frame match's clamped position IS in-bounds, just the wrong
        # region -- so noCropFigure must say so distinctly rather than
        # reusing the generic no-overlap wording.
        assert "from a run before padded crops existed" in _INDEX_HTML

    def test_padded_crops_show_a_badge_and_the_preview_explains_padding_not_shrinking(self):
        # Unit U: a crop whose box was reconstructed past the low-mag frame
        # (out_of_frame, skipped_out_of_bounds, or a manual-anchor overhang)
        # is now written at its full intended size with synthetic
        # background-fill pixels, not shrunk to only the part that exists --
        # the manual-anchor preview must describe that instead of the old
        # "(no padding)" wording, and a padded crop must be visibly flagged
        # so a reviewer knows part of it is synthetic, not a real capture.
        assert "no padding" not in _INDEX_HTML
        assert "background padding" in _INDEX_HTML
        assert "paddedBadge" in _INDEX_HTML
        assert "isPaddedCrop" in _INDEX_HTML

    def test_clicking_an_image_opens_a_full_resolution_modal_viewer(self):
        for needle in (
            "image-modal", "openImageModal", "closeImageModal", "Escape", "full=1",
            'setAttribute("role", "dialog")', "naturalWidth",
        ):
            assert needle in _INDEX_HTML, needle

    def test_layout_suggestion_is_a_badge_and_seeds_the_drag_overlay(self):
        for needle in ("layout_x", "Layout suggests", "layoutBadge"):
            assert needle in _INDEX_HTML, needle

    def test_crop_urls_are_versioned_so_a_re_cropped_image_is_never_served_from_cache(self):
        # A manual anchor rewrites the crop file in place (same URL), so the
        # card must ask for it with the record's run_id or the browser keeps
        # showing the old crop after Apply.
        assert "&v=${encodeURIComponent(item.run_id" in _INDEX_HTML

    def test_reset_all_button_needs_a_second_confirming_click(self):
        for needle in ("Reset this object", "/api/reset", "Click again to confirm"):
            assert needle in _INDEX_HTML, needle

    def test_a_pair_is_shown_in_equal_sized_frames_and_images_can_be_enlarged(self):
        # Both figures of a pair share one aspect ratio (the tile's), a
        # partial crop sits at its true position inside that frame, and an
        # "Image size" control lets the operator enlarge images past the
        # window width (plain browser zoom just re-flows them to 100%).
        for needle in ("image-frame", "--tile-ar", "intended_box", "Image size", "--img-w", "partial-crop"):
            assert needle in _INDEX_HTML, needle

    def test_anchor_panel_has_a_drag_overlay_mode(self):
        # Unit Q: drag the scaled high-mag tile over the low-mag image.
        for needle in (
            "Drag overlay", "Click two points", "anchor-tile-overlay", "setPointerCapture",
            "ArrowLeft", "anchor-opacity", "x_min: state.x", "anchor-crop-canvas",
        ):
            assert needle in _INDEX_HTML, needle

    def test_anchor_panel_offers_a_partial_crop_instead_of_a_dead_end_message(self):
        # Unit P: overhang is informative, not blocking, while enough is visible.
        assert "preview.applicable" in _INDEX_HTML
        assert "Partial crop" in _INDEX_HTML
        assert "Re-click so the same point sits further from that edge" not in _INDEX_HTML

    def test_anchor_panel_previews_the_crop_box_and_gates_apply_on_it(self):
        # Unit I: server-computed preview, drawn as an overlay on the
        # low-mag image; Apply stays disabled unless the box is in bounds;
        # failures show inline (not via the old generic alert()); a stale
        # preview response must never overwrite a newer one.
        assert "/api/manual-anchor/preview" in _INDEX_HTML
        assert "anchor-box-overlay" in _INDEX_HTML
        assert "anchor-status" in _INDEX_HTML
        assert "previewSeq" in _INDEX_HTML
        assert "Could not apply this manual anchor" not in _INDEX_HTML
        # A failed Apply must not re-enable the button past the in-bounds
        # gate, and closed panels must not leave resize listeners behind.
        assert "canApply" in _INDEX_HTML
        assert "removeEventListener" in _INDEX_HTML

    def test_cards_surface_sift_agreement_and_out_of_frame_and_sort_disagreements_first(self):
        # Unit K: SIFT disagreement is a badge + sort-to-top (status and
        # crops unchanged). Unit U: out_of_frame cards now always have a
        # (padded) crop; "No crop" still applies to the remaining no-crop
        # cases (error, or a no_plausible_match box with no overlap at all).
        assert "sift_agreement" in _INDEX_HTML
        assert "disagree" in _INDEX_HTML
        assert "sortDisagreementsFirst" in _INDEX_HTML
        assert "out_of_frame" in _INDEX_HTML
        assert "No crop" in _INDEX_HTML

    def test_out_of_frame_cards_still_offer_manual_placement(self):
        # Unit P/Q: a tile past the frame can be placed by hand (partial
        # crop), so the anchor button must not be hidden for out_of_frame.
        assert 'if (item.status !== "out_of_frame") {\n    const anchorToggleBtn' not in _INDEX_HTML
        assert "Place it by hand" in _INDEX_HTML

    def test_embedded_javascript_is_syntactically_valid(self, tmp_path):
        # _INDEX_HTML is a plain (non-raw) Python triple-quoted string, so
        # a literal "\n" written in the JS source is silently consumed by
        # PYTHON's own string escaping and becomes a real newline
        # character embedded in the served page, not the two-character
        # "\n" escape sequence JS needs inside a double-quoted string
        # literal -- this actually happened (an alert() message broke the
        # whole script, which is why nothing on the page responded to
        # clicks at all, not just weak visual feedback). Nothing else in
        # this test suite parses the JS, so a broken script would
        # otherwise only be caught by opening a real browser and reading
        # its console.
        node = shutil.which("node")
        if node is None:
            pytest.skip("node not available in this environment")
        script_start = _INDEX_HTML.index("<script>") + len("<script>")
        script_end = _INDEX_HTML.index("</script>")
        script = _INDEX_HTML[script_start:script_end]
        script_path = tmp_path / "review_app_index.js"
        script_path.write_text(script, encoding="utf-8")
        result = subprocess.run([node, "--check", str(script_path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr

    def test_page_wires_up_manual_anchor_and_reprocess_controls(self):
        # A click coordinate must be computed from the actual rendered
        # image box (getBoundingClientRect), never offsetX -- offsetX is
        # unreliable when the click event's target is a child element, and
        # is the exact seam advisor flagged as untested by the earlier
        # Python-only coordinate-math sanity check.
        assert "getBoundingClientRect" in _INDEX_HTML
        assert "offsetX" not in _INDEX_HTML
        assert "/images/low" in _INDEX_HTML
        assert "/api/manual-anchor" in _INDEX_HTML
        assert "/api/reprocess" in _INDEX_HTML
        assert "manual_needed" in _INDEX_HTML


class TestReviewAppSmoke:
    def test_api_queue_matches_what_the_store_computes(self, tmp_path):
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        record = _write_fixture_manifest(output_root)

        server = run_server(output_root, input_root, decisions_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/queue", timeout=5) as resp:
                payload = json.loads(resp.read())
        finally:
            server.shutdown()
            thread.join(timeout=5)

        assert len(payload) == 1
        item = payload[0]
        expected_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)
        assert item["pair_key"] == expected_key
        assert item["sample"] == "Sample"
        assert item["high_image"] == "Sample/10x/10x-1.tif"
        assert item["decision"] is None  # no review recorded yet

    def test_queue_and_history_expose_the_actor_field(self, tmp_path):
        # Code-review finding (LOW-MEDIUM): review_store.ReviewDecision.actor
        # exists specifically so Phase 7 sign-off can tell a stakeholder's
        # own decision apart from an automated one (e.g. the reprocess
        # convergence policy's actor="claude-code" auto-mark) -- that's
        # unreachable through the app itself unless the API actually
        # returns it.
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        record = _write_fixture_manifest(output_root)
        pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)

        server = run_server(output_root, input_root, decisions_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            body = json.dumps({"pair_key": pair_key, "decision": "manual_needed", "notes": "n"}).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/review", data=body,
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/queue", timeout=5) as resp:
                queue = json.loads(resp.read())
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/history", timeout=5) as resp:
                history = json.loads(resp.read())
        finally:
            server.shutdown()
            thread.join(timeout=5)

        assert queue[0]["actor"] == "human"
        assert history[0]["actor"] == "human"

    def test_post_review_persists_and_shows_up_in_the_next_queue_read(self, tmp_path):
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        _write_fixture_manifest(output_root)

        server = run_server(output_root, input_root, decisions_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/queue", timeout=5) as resp:
                pair_key = json.loads(resp.read())[0]["pair_key"]

            body = json.dumps({"pair_key": pair_key, "decision": "regenerate", "notes": "box looks off"}).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/review", data=body,
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/queue", timeout=5) as resp:
                payload = json.loads(resp.read())
        finally:
            server.shutdown()
            thread.join(timeout=5)

        assert payload[0]["decision"] == "regenerate"
        assert payload[0]["notes"] == "box looks off"

        # And it must have survived independently of output_root, per the
        # store's own guarantee -- confirm the file exists where expected.
        assert decisions_path.is_file()

    def test_images_crop_serves_a_real_image_when_output_crop_path_is_cwd_relative(self, tmp_path, monkeypatch):
        # Regression: pipeline.py writes output_crop_path relative to
        # whatever cwd the batch run itself used (see pipeline.py's
        # out_dir = pair_output_dir(output_root, ...)), NOT relative to
        # output_root -- when output_root is itself a relative CLI
        # argument (the normal case), a naive `output_root / crop_path`
        # join in the image endpoint double-prefixes the path and always
        # 404s. Reproduced hermetically via monkeypatch.chdir rather than
        # depending on the real test-runner's cwd.
        monkeypatch.chdir(tmp_path)
        output_root_rel = "output"
        output_root = tmp_path / output_root_rel
        input_root = tmp_path / "input"

        crop_rel_path = f"{output_root_rel}/Sample/5x_to_10x/crops/crop.tif"
        crop_abs_path = tmp_path / crop_rel_path
        crop_abs_path.parent.mkdir(parents=True)
        cv2.imwrite(str(crop_abs_path), np.full((20, 20), 128, dtype=np.uint8))

        record = ManifestRecord(
            sample="Sample", low_mag=5, high_mag=10,
            low_image="Sample/5x.tif", high_image="Sample/10x/10x-1.tif",
            pair_kind="adjacent", status="skipped_low_confidence",
            crop_box=CropBox(x_min=0, y_min=0, x_max=9, y_max=9), scale=0.5,
            confidence=1.5, confidence_threshold_used=None, registration_method="direct",
            chain_hops=(), chain_intermediate_images=(), reason="below threshold",
            output_crop_path=crop_rel_path, run_id="run1", pipeline_version="0.1.0",
        )
        write_manifest_json([record], output_root / "Sample" / "5x_to_10x" / "manifest.json")
        pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)

        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        server = run_server(output_root, input_root, decisions_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/images/crop?key={pair_key}", timeout=5) as resp:
                assert resp.status == 200
                assert resp.headers["Content-Type"] == "image/jpeg"
                assert len(resp.read()) > 0
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_post_review_rejects_a_non_json_content_type(self, tmp_path):
        # Closes a cross-origin blind-write vector (security review
        # finding): a plain HTML form with enctype="text/plain" skips CORS
        # preflight entirely and would otherwise reach do_POST regardless
        # of the page's own Content-Type header. Requiring
        # application/json is a cheap, non-intrusive check that a form
        # submission can't produce -- forms can't set an arbitrary
        # Content-Type without triggering the preflight this is meant to
        # route around.
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        record = _write_fixture_manifest(output_root)
        pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        server = run_server(output_root, input_root, decisions_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            body = json.dumps({"pair_key": pair_key, "decision": "accept"}).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/review", data=body,
                headers={"Content-Type": "text/plain"}, method="POST",
            )
            try:
                urllib.request.urlopen(req, timeout=5)
                assert False, "expected a 400 for a non-JSON content type"
            except urllib.error.HTTPError as e:
                assert e.code == 400
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_post_review_rejects_a_non_object_json_body(self, tmp_path):
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        _write_fixture_manifest(output_root)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        server = run_server(output_root, input_root, decisions_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            body = json.dumps([1, 2, 3]).encode()  # valid JSON, not an object
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/review", data=body,
                headers={"Content-Type": "application/json"}, method="POST",
            )
            try:
                urllib.request.urlopen(req, timeout=5)
                assert False, "expected a 400 for a non-object JSON body"
            except urllib.error.HTTPError as e:
                assert e.code == 400
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_post_review_rejects_a_malformed_content_length_header(self, tmp_path):
        import http.client

        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        _write_fixture_manifest(output_root)
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        server = run_server(output_root, input_root, decisions_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.connect()
            body = b'{"pair_key": "x", "decision": "accept"}'
            conn.putrequest("POST", "/api/review", skip_accept_encoding=True)
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", "not-a-number")
            conn.endheaders()
            conn.send(body)
            resp = conn.getresponse()
            assert resp.status == 400
            conn.close()
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_images_crop_rejects_a_path_outside_output_root(self, tmp_path, monkeypatch):
        # A crafted output_crop_path pointing outside output_root (e.g. via
        # "..") must not be served -- defense in depth even though this
        # value always comes from server-trusted manifest data today.
        monkeypatch.chdir(tmp_path)
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        outside_secret = tmp_path / "outside_secret.tif"
        cv2.imwrite(str(outside_secret), np.zeros((5, 5), dtype=np.uint8))

        record = ManifestRecord(
            sample="Sample", low_mag=5, high_mag=10,
            low_image="Sample/5x.tif", high_image="Sample/10x/10x-1.tif",
            pair_kind="adjacent", status="skipped_low_confidence",
            crop_box=CropBox(x_min=0, y_min=0, x_max=9, y_max=9), scale=0.5,
            confidence=1.5, confidence_threshold_used=None, registration_method="direct",
            chain_hops=(), chain_intermediate_images=(), reason="below threshold",
            output_crop_path="../outside_secret.tif", run_id="run1", pipeline_version="0.1.0",
        )
        write_manifest_json([record], output_root / "Sample" / "5x_to_10x" / "manifest.json")
        pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)

        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        server = run_server(output_root, input_root, decisions_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/images/crop?key={pair_key}", timeout=5)
                assert False, "expected a 404 for a path escaping output_root"
            except urllib.error.HTTPError as e:
                assert e.code == 404
        finally:
            server.shutdown()
            thread.join(timeout=5)


def _write_solid_image(path, width, height, value=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return img


class TestManualAnchorAndReprocessEndpoints:
    def _start(self, output_root, input_root, decisions_path):
        server = run_server(output_root, input_root, decisions_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread

    def _stop(self, server, thread):
        server.shutdown()
        thread.join(timeout=5)

    def _post_json(self, port, path, payload):
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}", data=body,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        return urllib.request.urlopen(req, timeout=5)

    def test_images_low_serves_the_full_low_mag_image(self, tmp_path):
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        _write_solid_image(input_root / "Sample" / "5x.tif", width=50, height=40)
        record = _write_fixture_manifest(output_root)
        pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)

        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/images/low?key={pair_key}", timeout=5) as resp:
                assert resp.status == 200
                assert resp.headers["Content-Type"] == "image/jpeg"
                assert len(resp.read()) > 0
        finally:
            self._stop(server, thread)

    def test_manual_anchor_patches_the_manifest_and_records_an_accept_decision(self, tmp_path):
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        _write_solid_image(input_root / "Sample" / "10x" / "10x-1.tif", width=1000, height=800, value=90)
        _write_solid_image(input_root / "Sample" / "20x" / "20x-1.tif", width=600, height=400, value=90)
        record = ManifestRecord(
            sample="Sample", low_mag=10, high_mag=20,
            low_image="Sample/10x/10x-1.tif", high_image="Sample/20x/20x-1.tif",
            pair_kind="adjacent", status="skipped_low_confidence", crop_box=None, scale=0.5,
            confidence=0.2, confidence_threshold_used=0.6, registration_method="pyramid_ncc",
            chain_hops=(), chain_intermediate_images=(), reason="confidence below threshold",
            output_crop_path=str(output_root / "Sample" / "10x_to_20x" / "crops" / "20x-1__crop_from_10x-1.tif"),
            run_id="run1", pipeline_version="0.1.0",
        )
        manifest_path = pair_output_dir(output_root, "Sample", 10, 20) / "manifest.json"
        write_manifest_json([record], manifest_path)
        pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)

        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            payload = {
                "pair_key": pair_key,
                "low_click_x": 400, "low_click_y": 300, "low_display_width": 1000, "low_display_height": 800,
                "high_click_x": 0, "high_click_y": 0, "high_display_width": 600, "high_display_height": 400,
            }
            with self._post_json(port, "/api/manual-anchor", payload) as resp:
                assert resp.status == 200
                body = json.loads(resp.read())
                assert body["status"] == "matched"
                assert body["registration_method"] == "manual_anchor"

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/queue", timeout=5) as resp:
                queue = json.loads(resp.read())
            assert queue[0]["decision"] == "accept"

            history = read_decision_history(decisions_path)
            assert len(history) == 1
            assert history[0].actor == "human"
        finally:
            self._stop(server, thread)

    def _anchor_preview_setup(self, tmp_path):
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        _write_solid_image(input_root / "Sample" / "10x" / "10x-1.tif", width=1000, height=800, value=90)
        _write_solid_image(input_root / "Sample" / "20x" / "20x-1.tif", width=600, height=400, value=90)
        record = ManifestRecord(
            sample="Sample", low_mag=10, high_mag=20,
            low_image="Sample/10x/10x-1.tif", high_image="Sample/20x/20x-1.tif",
            pair_kind="adjacent", status="skipped_low_confidence", crop_box=None, scale=0.5,
            confidence=0.2, confidence_threshold_used=0.6, registration_method="pyramid_ncc",
            chain_hops=(), chain_intermediate_images=(), reason="confidence below threshold",
            output_crop_path=str(output_root / "Sample" / "10x_to_20x" / "crops" / "20x-1__crop_from_10x-1.tif"),
            run_id="run1", pipeline_version="0.1.0",
        )
        manifest_path = pair_output_dir(output_root, "Sample", 10, 20) / "manifest.json"
        write_manifest_json([record], manifest_path)
        pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)
        return output_root, input_root, decisions_path, manifest_path, pair_key

    def _preview_payload(self, pair_key, low_x, low_y):
        return {
            "pair_key": pair_key,
            "low_click_x": low_x, "low_click_y": low_y, "low_display_width": 1000, "low_display_height": 800,
            "high_click_x": 0, "high_click_y": 0, "high_display_width": 600, "high_display_height": 400,
        }

    def test_manual_anchor_preview_reports_an_in_bounds_box_without_writing(self, tmp_path):
        output_root, input_root, decisions_path, manifest_path, pair_key = self._anchor_preview_setup(tmp_path)
        before = manifest_path.read_bytes()
        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            with self._post_json(port, "/api/manual-anchor/preview", self._preview_payload(pair_key, 400, 300)) as resp:
                assert resp.status == 200
                body = json.loads(resp.read())
            assert body["in_bounds"] is True
            assert body["box"] == {"x_min": 400, "y_min": 300, "x_max": 699, "y_max": 499}
            assert body["low_width"] == 1000 and body["low_height"] == 800
            assert manifest_path.read_bytes() == before
            assert not decisions_path.exists()
        finally:
            self._stop(server, thread)

    def test_manual_anchor_preview_reports_clipping_as_a_200_not_an_error(self, tmp_path):
        output_root, input_root, decisions_path, _, pair_key = self._anchor_preview_setup(tmp_path)
        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            with self._post_json(port, "/api/manual-anchor/preview", self._preview_payload(pair_key, 900, 700)) as resp:
                assert resp.status == 200
                body = json.loads(resp.read())
            assert body["in_bounds"] is False
            assert body["overflow"] == {"left": 0, "top": 0, "right": 200, "bottom": 100}
            assert body["applicable"] is True
            assert body["visible_fraction"] == pytest.approx(100 * 100 / (300 * 200), abs=1e-3)
        finally:
            self._stop(server, thread)

    def _fetch_image_shape(self, port, query):
        import cv2
        import numpy as np

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/images/high?{query}", timeout=5) as resp:
            assert resp.headers["Content-Type"] == "image/jpeg"
            return cv2.imdecode(np.frombuffer(resp.read(), np.uint8), cv2.IMREAD_GRAYSCALE).shape

    def test_images_are_served_with_no_cache_so_rewritten_crops_show_up(self, tmp_path):
        output_root, input_root, decisions_path, _, pair_key = self._anchor_preview_setup(tmp_path)
        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/images/high?key={pair_key}", timeout=5) as resp:
                assert "no-cache" in resp.headers["Cache-Control"]
        finally:
            self._stop(server, thread)

    def test_images_are_thumbnails_by_default_and_full_resolution_on_request(self, tmp_path):
        # The modal viewer asks for full=1 (native pixels); the card grid keeps
        # the 700px thumbnails so ~50 cards stay light. width=N is a middle
        # option; anything unusable is a 400, not a silent fallback.
        output_root, input_root, decisions_path, _, pair_key = self._anchor_preview_setup(tmp_path)
        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            assert self._fetch_image_shape(port, f"key={pair_key}") == (467, 700)
            assert self._fetch_image_shape(port, f"key={pair_key}&full=1") == (400, 600)
            assert self._fetch_image_shape(port, f"key={pair_key}&width=300") == (200, 300)
            for bad in ("width=abc", "width=0", "width=99999", "width=-5"):
                with pytest.raises(urllib.error.HTTPError) as err:
                    self._fetch_image_shape(port, f"key={pair_key}&{bad}")
                assert err.value.code == 400
        finally:
            self._stop(server, thread)

    def test_reset_endpoint_returns_every_reviewed_pair_to_pending(self, tmp_path):
        output_root, input_root, decisions_path, _, pair_key = self._anchor_preview_setup(tmp_path)
        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            with self._post_json(port, "/api/review", {"pair_key": pair_key, "decision": "accept"}) as resp:
                assert resp.status == 200
            with self._post_json(port, "/api/reset", {}) as resp:
                assert json.loads(resp.read()) == {"reset_count": 1}
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/queue", timeout=5) as resp:
                (item,) = json.loads(resp.read())
            assert item["decision"] is None
            assert len(read_decision_history(decisions_path)) == 2  # history kept
            with self._post_json(port, "/api/reset", {}) as resp:
                assert json.loads(resp.read()) == {"reset_count": 0}
        finally:
            self._stop(server, thread)

    def test_queue_items_carry_the_layout_suggestion(self, tmp_path):
        output_root, input_root, decisions_path, manifest_path, pair_key = self._anchor_preview_setup(tmp_path)
        from magniprep.manifest import read_manifest_json
        from dataclasses import replace as _replace

        (record,) = read_manifest_json(manifest_path)
        write_manifest_json([_replace(record, layout_x=-5, layout_y=7, layout_agreeing_tiles=3)], manifest_path)
        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/queue", timeout=5) as resp:
                (item,) = json.loads(resp.read())
            assert (item["layout_x"], item["layout_y"], item["layout_agreeing_tiles"]) == (-5, 7, 3)
        finally:
            self._stop(server, thread)

    def test_queue_items_carry_the_intended_box(self, tmp_path):
        output_root, input_root, decisions_path, manifest_path, pair_key = self._anchor_preview_setup(tmp_path)
        from magniprep.manifest import read_manifest_json
        from dataclasses import replace as _replace

        (record,) = read_manifest_json(manifest_path)
        write_manifest_json([_replace(record, intended_box=CropBox(-5, 0, 294, 199))], manifest_path)
        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/queue", timeout=5) as resp:
                (item,) = json.loads(resp.read())
            assert item["intended_box"] == {"x_min": -5, "y_min": 0, "x_max": 294, "y_max": 199}
        finally:
            self._stop(server, thread)

    def test_placement_preview_and_apply_work_over_http(self, tmp_path):
        output_root, input_root, decisions_path, manifest_path, pair_key = self._anchor_preview_setup(tmp_path)
        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            with self._post_json(port, "/api/manual-anchor/preview", {"pair_key": pair_key, "x_min": -100, "y_min": 300}) as resp:
                body = json.loads(resp.read())
            assert body["box"] == {"x_min": -100, "y_min": 300, "x_max": 199, "y_max": 499}
            assert body["applicable"] is True and body["overflow"]["left"] == 100
            assert not decisions_path.exists()
            with self._post_json(port, "/api/manual-anchor", {"pair_key": pair_key, "x_min": 120, "y_min": 340}) as resp:
                assert resp.status == 200
            history = read_decision_history(decisions_path)
            assert len(history) == 1 and history[0].decision == "accept"
        finally:
            self._stop(server, thread)

    def test_malformed_or_non_finite_placement_is_a_400(self, tmp_path):
        output_root, input_root, decisions_path, _, pair_key = self._anchor_preview_setup(tmp_path)
        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            for route in ("/api/manual-anchor/preview", "/api/manual-anchor"):
                for payload in (
                    {"pair_key": pair_key, "x_min": 10},
                    {"pair_key": pair_key, "x_min": "abc", "y_min": 5},
                    {"pair_key": pair_key, "x_min": float("nan"), "y_min": 5},
                    {"pair_key": pair_key, "x_min": 1e400, "y_min": 5},
                ):
                    with pytest.raises(urllib.error.HTTPError) as err:
                        self._post_json(port, route, payload)
                    assert err.value.code == 400
        finally:
            self._stop(server, thread)

    def test_manual_anchor_preview_rejects_unknown_pair_and_malformed_body(self, tmp_path):
        output_root, input_root, decisions_path, _, pair_key = self._anchor_preview_setup(tmp_path)
        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            with pytest.raises(urllib.error.HTTPError) as unknown:
                self._post_json(port, "/api/manual-anchor/preview", self._preview_payload("nope", 1, 1))
            assert unknown.value.code == 404
            with pytest.raises(urllib.error.HTTPError) as malformed:
                self._post_json(port, "/api/manual-anchor/preview", {"pair_key": pair_key})
            assert malformed.value.code == 400
        finally:
            self._stop(server, thread)

    def test_anchor_routes_reject_non_finite_coordinates_with_400(self, tmp_path):
        # json.loads accepts NaN/Infinity and float() passes them through;
        # Infinity used to reach matlab_round and raise an uncaught
        # OverflowError, killing the handler thread with no HTTP response.
        output_root, input_root, decisions_path, _, pair_key = self._anchor_preview_setup(tmp_path)
        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            for route in ("/api/manual-anchor/preview", "/api/manual-anchor"):
                for bad in (float("inf"), float("-inf"), float("nan")):
                    payload = self._preview_payload(pair_key, bad, 300)
                    with pytest.raises(urllib.error.HTTPError) as err:
                        self._post_json(port, route, payload)
                    assert err.value.code == 400, (route, bad)
        finally:
            self._stop(server, thread)

    def test_queue_exposes_verification_fields_and_lists_out_of_frame_items_without_a_crop(self, tmp_path):
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        _write_solid_image(input_root / "Sample" / "10x" / "10x-1.tif", width=100, height=80)
        record = ManifestRecord(
            sample="Sample", low_mag=5, high_mag=10,
            low_image="Sample/5x.tif", high_image="Sample/10x/10x-1.tif",
            pair_kind="adjacent", status="out_of_frame", crop_box=None, scale=0.5,
            confidence=1.1, confidence_threshold_used=None, registration_method="pyramid_ncc",
            chain_hops=(), chain_intermediate_images=(), reason="tile extends past the frame",
            output_crop_path=None, run_id="run1", pipeline_version="0.1.0",
            out_of_frame_overhang_x=276, out_of_frame_overhang_y=0,
            sift_agreement="disagree", sift_dx=-40.0, sift_dy=3.0, sift_inliers=12, sift_scale_ratio=0.99,
        )
        write_manifest_json([record], pair_output_dir(output_root, "Sample", 5, 10) / "manifest.json")
        pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)

        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/queue", timeout=5) as resp:
                queue = json.loads(resp.read())
            assert len(queue) == 1
            item = queue[0]
            assert item["status"] == "out_of_frame"
            assert item["output_crop_path"] is None
            assert item["out_of_frame_overhang_x"] == 276 and item["out_of_frame_overhang_y"] == 0
            assert item["sift_agreement"] == "disagree"
            assert (item["sift_dx"], item["sift_dy"], item["sift_inliers"]) == (-40.0, 3.0, 12)

            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/images/crop?key={pair_key}", timeout=5)
            assert err.value.code == 404
        finally:
            self._stop(server, thread)

    def test_manual_anchor_rejects_an_anchor_with_too_little_of_the_tile_visible_with_400(self, tmp_path):
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        _write_solid_image(input_root / "Sample" / "10x" / "10x-1.tif", width=1000, height=800, value=90)
        _write_solid_image(input_root / "Sample" / "20x" / "20x-1.tif", width=600, height=400, value=90)
        record = ManifestRecord(
            sample="Sample", low_mag=10, high_mag=20,
            low_image="Sample/10x/10x-1.tif", high_image="Sample/20x/20x-1.tif",
            pair_kind="adjacent", status="skipped_low_confidence", crop_box=None, scale=0.5,
            confidence=0.2, confidence_threshold_used=0.6, registration_method="pyramid_ncc",
            chain_hops=(), chain_intermediate_images=(), reason="confidence below threshold",
            output_crop_path=str(output_root / "Sample" / "10x_to_20x" / "crops" / "20x-1__crop_from_10x-1.tif"),
            run_id="run1", pipeline_version="0.1.0",
        )
        manifest_path = pair_output_dir(output_root, "Sample", 10, 20) / "manifest.json"
        write_manifest_json([record], manifest_path)
        pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)

        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            payload = {
                "pair_key": pair_key,
                "low_click_x": 985, "low_click_y": 300, "low_display_width": 1000, "low_display_height": 800,
                "high_click_x": 0, "high_click_y": 0, "high_display_width": 600, "high_display_height": 400,
            }
            try:
                self._post_json(port, "/api/manual-anchor", payload)
                assert False, "expected a 400 for an out-of-bounds anchor"
            except urllib.error.HTTPError as e:
                assert e.code == 400
            # Nothing must have been written on a rejected override.
            assert not decisions_path.exists() or read_decision_history(decisions_path) == []
        finally:
            self._stop(server, thread)

    def test_reprocess_marks_an_unchanged_regenerate_pair_as_manual_needed(self, tmp_path):
        # Registration is deterministic: reprocessing a pair whose inputs
        # haven't changed always reproduces the identical result, so
        # leaving it flagged "regenerate" would make the Reprocess button
        # loop forever. Per advisor guidance, an unchanged result is the
        # signal that this pair genuinely needs a human's manual anchor,
        # not another automated retry -- so the HTTP layer (not
        # review_actions.py, which stays pure) auto-marks it manual_needed,
        # attributed to "claude-code" so Phase 7 sign-off can still tell
        # this apart from the stakeholder's own decisions.
        from magniprep.discovery import discover_samples
        from magniprep.pipeline import run_sample
        from magniprep.config import PipelineConfig
        from magniprep.registration import RegistrationConfig
        from magniprep.chaining import ChainConfig
        from magniprep.review_store import load_review_queue

        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        _write_solid_image(input_root / "Sample" / "10x" / "10x-1.tif", width=800, height=600, value=90)
        _write_solid_image(input_root / "Sample" / "20x" / "20x-1.tif", width=400, height=300, value=90)
        sample = discover_samples(input_root)[0]
        run_sample(sample, input_root, output_root, PipelineConfig(), RegistrationConfig(), ChainConfig(), run_id="baseline")

        item = load_review_queue(output_root)[0]
        save_review(decisions_path, item, decision="regenerate", notes="please retry")

        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            with self._post_json(port, "/api/reprocess", {}) as resp:
                assert resp.status == 200
                body = json.loads(resp.read())
            assert body["reprocessed_count"] == 1
            assert body["auto_marked_manual_needed"] == 1

            latest = read_decision_history(decisions_path)[-1]
            assert latest.pair_key == item.pair_key
            assert latest.decision == "manual_needed"
            assert latest.actor == "claude-code"
        finally:
            self._stop(server, thread)

    def test_reprocess_returns_empty_summary_when_nothing_is_flagged(self, tmp_path):
        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        _write_fixture_manifest(output_root)

        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            with self._post_json(port, "/api/reprocess", {}) as resp:
                assert resp.status == 200
                body = json.loads(resp.read())
            assert body["reprocessed_count"] == 0
        finally:
            self._stop(server, thread)

    def test_reprocess_reports_a_per_pair_failure_without_crashing_or_auto_marking_it(self, tmp_path, monkeypatch):
        # Code-review finding (HIGH): an outcome with an error set has
        # new_record=None -- the handler must not blindly read
        # outcome.new_record.sample etc. (that would crash with no HTTP
        # response at all) and must not auto-mark a FAILED pair
        # manual_needed (only a genuinely unchanged SUCCESS should be).
        from magniprep.discovery import discover_samples
        from magniprep.pipeline import run_sample
        from magniprep.config import PipelineConfig
        from magniprep.registration import RegistrationConfig
        from magniprep.chaining import ChainConfig
        from magniprep.review_store import load_review_queue
        import magniprep.pipeline as pipeline_module

        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"

        _write_solid_image(input_root / "Sample" / "10x" / "10x-1.tif", width=800, height=600, value=90)
        _write_solid_image(input_root / "Sample" / "20x" / "20x-1.tif", width=400, height=300, value=90)
        sample = discover_samples(input_root)[0]
        run_sample(
            sample, input_root, output_root, PipelineConfig(), RegistrationConfig(), ChainConfig(),
            run_id="baseline",
        )
        item = load_review_queue(output_root)[0]
        save_review(decisions_path, item, decision="regenerate", notes="please retry")

        def always_fails(image, box, output_path):
            raise OSError("simulated disk-full failure")

        monkeypatch.setattr(pipeline_module, "write_crop", always_fails)

        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port
            with self._post_json(port, "/api/reprocess", {}) as resp:
                assert resp.status == 200
                body = json.loads(resp.read())
            assert body["reprocessed_count"] == 1
            assert body["error_count"] == 1
            assert body["auto_marked_manual_needed"] == 0

            # The failed pair must NOT have gotten an auto manual_needed decision.
            history = read_decision_history(decisions_path)
            assert len(history) == 1  # only the original "regenerate" save_review above
            assert history[0].decision == "regenerate"
        finally:
            self._stop(server, thread)

    def test_concurrent_post_requests_are_serialized_not_interleaved(self, tmp_path, monkeypatch):
        # Code-review finding (MEDIUM): patch_manifest_record is a plain
        # read-full-file -> mutate -> write-full-file operation with no
        # locking, and ThreadingHTTPServer runs each connection on its own
        # thread -- an operator clicking Manual anchor on one pair while a
        # Reprocess for the same sample is still in flight could silently
        # lose one write. Proven here with a deterministic, event-driven
        # handshake (no sleep-based timing race): a slow first request
        # holds the lock inside save_review while a second request tries
        # to start; the second must not be observed starting until the
        # first has fully released the lock.
        import threading as th
        import magniprep.review_app as review_app_module

        output_root = tmp_path / "output"
        input_root = tmp_path / "input"
        decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
        record = _write_fixture_manifest(output_root)
        pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)

        entered = th.Event()
        release = th.Event()
        second_entered = th.Event()
        order = []
        real_save_review = review_app_module.save_review

        def slow_save_review(*args, **kwargs):
            order.append("first-entered")
            entered.set()
            release.wait(timeout=5)
            order.append("first-exiting")
            return real_save_review(*args, **kwargs)

        def fast_save_review(*args, **kwargs):
            order.append("second-entered")
            second_entered.set()
            return real_save_review(*args, **kwargs)

        server, thread = self._start(output_root, input_root, decisions_path)
        try:
            port = server.server_port

            monkeypatch.setattr(review_app_module, "save_review", slow_save_review)
            first_thread = th.Thread(
                target=lambda: self._post_json(
                    port, "/api/review", {"pair_key": pair_key, "decision": "accept"}
                ).close()
            )
            first_thread.start()
            assert entered.wait(timeout=5), "first request never reached save_review"

            monkeypatch.setattr(review_app_module, "save_review", fast_save_review)
            second_thread = th.Thread(
                target=lambda: self._post_json(
                    port, "/api/review", {"pair_key": pair_key, "decision": "regenerate", "notes": "x"}
                ).close()
            )
            second_thread.start()

            # If the shared lock is missing, the second request runs
            # concurrently and this fires while the first is still
            # blocked -- a bounded wait for a signal the racing thread
            # itself sets, not a blind sleep-then-hope.
            assert not second_entered.wait(timeout=1), (
                "second request entered save_review while the first request was still "
                "holding it -- writes are not serialized"
            )

            release.set()
            first_thread.join(timeout=5)
            second_thread.join(timeout=5)
        finally:
            self._stop(server, thread)

        assert order == ["first-entered", "first-exiting", "second-entered"]
