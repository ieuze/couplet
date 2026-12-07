interface Env {
  BACKEND_URL: string;
}

export const onRequestGet: PagesFunction<Env> = async ({ env }) => {
  const backendBase = (env.BACKEND_URL || "").replace(/\/$/, "");
  if (!backendBase) {
    return new Response(JSON.stringify({ status: "unconfigured" }), {
      status: 500,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  }
  try {
    const res = await fetch(`${backendBase}/health`);
    const body = await res.text();
    return new Response(body, {
      status: res.status,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  } catch {
    return new Response(JSON.stringify({ status: "sleeping" }), {
      status: 503,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  }
};
