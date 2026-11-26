FROM node:22-bookworm-slim@sha256:83f487e0a63425e5b4d146fb5e5be574bcbe1b7b843d3ebafdd95eaf7767a7e5

WORKDIR /app
COPY --chown=node:node server.js verify_target.js package.json package-lock.json ./
COPY --chown=node:node vendor/jquery-3.4.1.min.js vendor/jquery-3.5.1.min.js ./vendor/
COPY --chown=node:node vendor/LICENSE.jquery.txt ./vendor/
USER node
ENV NODE_ENV=production PORT=8080
CMD ["node", "server.js"]
