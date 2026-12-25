// Service Worker — минимальный offline-кэш для статики (HTML, иконки, exifr CDN).
// API-запросы (POST /api/v1/measure) НЕ кэшируем — они должны идти на бэкенд.

const CACHE_NAME = 'cv-dim-v9-manual-box-illustration';
const PRECACHE = [
    '/',
    '/static/manifest.json',
    '/static/icons/icon-192.png',
    '/static/icons/icon-512.png',
    '/static/icons/apple-touch-icon.png',
    '/static/tips/tip-frame.gif',
    '/static/tips/tip-card.gif',
    '/static/tips/tip-angle.gif',
    '/static/tips/tip-multi.gif',
];

self.addEventListener('install', (event) => {
    event.waitUntil(
        caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE))
    );
    self.skipWaiting();
});

self.addEventListener('activate', (event) => {
    event.waitUntil(
        caches.keys().then((keys) =>
            Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
        )
    );
    self.clients.claim();
});

self.addEventListener('fetch', (event) => {
    const url = new URL(event.request.url);

    // Никогда не кэшируем API
    if (url.pathname.startsWith('/api/')) return;

    // Только GET
    if (event.request.method !== 'GET') return;

    // Stale-while-revalidate для статики
    event.respondWith(
        caches.open(CACHE_NAME).then(async (cache) => {
            const cached = await cache.match(event.request);
            const network = fetch(event.request)
                .then((resp) => {
                    if (resp.ok) cache.put(event.request, resp.clone());
                    return resp;
                })
                .catch(() => cached);
            return cached || network;
        })
    );
});
