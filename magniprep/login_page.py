"""The sign-in page served in place of the review app until a visitor has a
valid session (see magniprep.passphrase_gate).

Server-supplied text is written with textContent, never innerHTML, so no
response body can inject markup into this page.
"""

LOGIN_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>MagniSynth sign in</title>
<style>
  :root { color-scheme: dark; --bg: #14161a; --panel: #1c1e23; --line: #2c2f36; --field: #101216;
    --text: #e8e8ea; --muted: #9a9ca8; --accent: #3a5bd0; --accent-hover: #4a6be0; --danger: #f28b8b; }
  * { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 1.5rem;
    background: var(--bg); color: var(--text); font-family: system-ui, sans-serif; }
  main { width: 100%; max-width: 23rem; }
  .kicker { font-size: .75rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin: 0 0 .4rem; }
  h1 { font-size: 1.6rem; font-weight: 650; line-height: 1.15; margin: 0 0 .5rem; }
  .lede { color: var(--muted); font-size: .9rem; line-height: 1.45; margin: 0 0 1.5rem; }
  form { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 1.25rem; }
  label { display: block; font-size: .85rem; font-weight: 600; margin: 0 0 .35rem; }
  input { width: 100%; background: var(--field); color: var(--text); border: 1px solid var(--line);
    border-radius: 8px; padding: .6rem .7rem; font: inherit; }
  input:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; border-color: var(--accent); }
  .hint { color: var(--muted); font-size: .78rem; margin: .35rem 0 1rem; }
  .field-gap { margin-top: 1rem; }
  .error { min-height: 1.3rem; margin: .9rem 0 .4rem; color: var(--danger); font-size: .85rem; }
  button { width: 100%; background: var(--accent); color: #fff; border: 0; border-radius: 8px;
    padding: .7rem 1rem; font: inherit; font-weight: 600; cursor: pointer; }
  button:hover:not(:disabled) { background: var(--accent-hover); }
  button:focus-visible { outline: 2px solid #fff; outline-offset: 2px; }
  button:disabled { opacity: .6; cursor: default; }
</style>
</head>
<body>
<main>
  <p class="kicker">Private workspace</p>
  <h1>MagniSynth crop review</h1>
  <p class="lede">Enter the passphrase you were given to review and correct the magnification crop pairs.</p>
  <form id="form" novalidate>
    <label for="name">Your name</label>
    <input id="name" name="name" type="text" autocomplete="name" maxlength="60" required aria-describedby="name-hint">
    <p class="hint" id="name-hint">Recorded next to each decision you make.</p>
    <label for="passphrase">Passphrase</label>
    <input id="passphrase" name="passphrase" type="password" autocomplete="current-password" required>
    <p class="error" id="error" role="alert"></p>
    <button id="submit" type="submit">Open the workspace</button>
  </form>
</main>
<script>
const form = document.getElementById("form");
const nameInput = document.getElementById("name");
const passphraseInput = document.getElementById("passphrase");
const errorBox = document.getElementById("error");
const submitButton = document.getElementById("submit");
nameInput.focus();

function failureMessage(status, body) {
  if (status === 429) {
    const minutes = Math.max(1, Math.ceil((body.retry_after || 60) / 60));
    return "Too many attempts. Try again in " + minutes + " minute" + (minutes === 1 ? "" : "s") + ".";
  }
  if (status === 401) return "That passphrase isn't right.";
  if (status === 400) return "Enter your name (up to 60 characters).";
  return "Could not sign in (error " + status + ").";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.textContent = "";
  submitButton.disabled = true;
  try {
    const response = await fetch("/api/login", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: nameInput.value, passphrase: passphraseInput.value }),
    });
    if (response.ok) { location.reload(); return; }
    const body = await response.json().catch(() => ({}));
    errorBox.textContent = failureMessage(response.status, body);
  } catch (error) {
    errorBox.textContent = "Could not reach the server.";
  } finally {
    submitButton.disabled = false;
    passphraseInput.value = "";
    passphraseInput.focus();
  }
});
</script>
</body>
</html>
"""
