FROM node:22-bookworm-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends chromium ca-certificates iproute2 \
 && rm -rf /var/lib/apt/lists/*
ENV CHROME_BIN=/usr/bin/chromium
# Test-only: the container itself is the network boundary; Chromium's own
# sandbox is disabled because Docker is already the isolation layer here.
ENTRYPOINT ["/usr/bin/chromium"]
CMD ["--headless=new", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage", "--remote-debugging-address=0.0.0.0", "--remote-debugging-port=9222", "--user-data-dir=/tmp/bba-profile", "about:blank"]
