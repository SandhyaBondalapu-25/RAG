# ── Build stage ──────────────────────────────────
FROM node:20-alpine AS build

WORKDIR /app

COPY package.json package-lock.json* ./
RUN npm install --legacy-peer-deps

COPY public/ public/
COPY src/ src/

# Point API calls at the backend container via nginx proxy
ENV REACT_APP_API_URL="http://backend:8000"
RUN npm run build

# ── Serve stage ──────────────────────────────────
FROM nginx:stable-alpine

COPY --from=build /app/build /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
