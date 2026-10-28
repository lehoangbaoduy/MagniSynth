# Review app image for Fly.io. Only the code lives in the image; the pipeline
# output, raw images and review decisions live on the attached volume at /data,
# so redeploying the app never touches them.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app
RUN useradd --create-home --uid 10001 magni
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY magniprep ./magniprep

# Manifests store crop paths relative to the directory the batch ran in, so the
# app must run from a directory that contains output/.
WORKDIR /data
USER magni
EXPOSE 8080

# FLY_APP_NAME is set by Fly; the public host is <app>.fly.dev. The passphrase
# comes from the MAGNIPREP_PASSPHRASE secret (never from this file).
# Fly-Client-IP keys the wrong-guess limiter per visitor. Thumbnails/in-progress
# uploads and deleted items live on the volume beside the data root, never in it
# (upload_features_PRD §9.1).
CMD ["sh", "-c", "exec python -m magniprep.review_app output 'magnification images' --bind 0.0.0.0 --port 8080 --hosted-host \"$FLY_APP_NAME.fly.dev\" --client-ip-header Fly-Client-IP --cache-root /data/cache --trash-root /data/trash"]
