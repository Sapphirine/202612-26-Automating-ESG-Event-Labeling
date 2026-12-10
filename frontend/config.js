// Connection settings of the frontend.
// The API (api/app) serves this folder at / and the REST API v1 at /api/v1, so the default apiBase is the relative "/api/v1" (same origin, no CORS).
//   mode "api":  read the real API (default).
//   mode "demo": use fictional sample data, for working on the page without a backend.
// To host the frontend somewhere else (nginx, Firebase), set apiBase to the full HTTPS address of the API, e.g. https://example.com/api/v1,
// and set CORS_ORIGINS of the API to the address of the frontend.
window.ESG_CONFIG = {
  mode: "api",
  apiBase: "/api/v1",
  pageSize: 50,
  timeZone: "America/New_York"
};
