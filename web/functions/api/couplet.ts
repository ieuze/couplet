interface Env {
  BACKEND_URL: string;
  CACHE_TTL_SECONDS?: string;
  RATE_LIMIT_PER_MIN?: string;
  COUPLET_CACHE?: KVNamespace;
}

interface CoupletRequestBody {
  upper?: string;
  reroll?: boolean;
  avoid?: string[];
  seed?: number | null;
}

const PUNCT_REPLACE: Record<string, string> = {
  ",": "，",
  ".": "。",
  ";": "；",
  ":": "：",
  "!": "！",
  "?": "？",
  "(": "（",
  ")": "）",
};

function normalizeUpper(input: string): string {
  return input
    .trim()
    .replace(/[,.;:!?()]/g, (ch) => PUNCT_REPLACE[ch] ?? ch)
    .replace(/\s+/g, "");
}

function jsonResp(data: unknown, status = 200, extraHeaders: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...extraHeaders,
    },
  });
}

async function checkRateLimit(env: Env, ip: string): Promise<boolean> {
  if (!env.COUPLET_CACHE) return true;
  const limit = Number(env.RATE_LIMIT_PER_MIN ?? "20");
  const minuteBucket = Math.floor(Date.now() / 60_000);
  const key = `rl:${ip}:${minuteBucket}`;
  const current = Number((await env.COUPLET_CACHE.get(key)) ?? "0");
  if (current >= limit) return false;
  await env.COUPLET_CACHE.put(key, String(current + 1), { expirationTtl: 90 });
  return true;
}

export const onRequestPost: PagesFunction<Env> = async ({ request, env }) => {
  let body: CoupletRequestBody;
  try {
    body = (await request.json()) as CoupletRequestBody;
  } catch {
    return jsonResp({ error: "invalid_json", message: "请求格式无效。" }, 400);
  }

  const upper = normalizeUpper(String(body.upper ?? ""));
  if (upper.length < 2 || upper.length > 32) {
    return jsonResp({ error: "invalid_length", message: "上联长度需在 2 到 32 字之间。" }, 400);
  }

  const reroll = Boolean(body.reroll);
  const cacheKey = `v1:couplet:${upper}`;

  // 1. Edge KV cache hit for default deterministic requests (<50ms, never wakes HF Space).
  if (!reroll && env.COUPLET_CACHE) {
    const cached = await env.COUPLET_CACHE.get(cacheKey);
    if (cached) {
      return new Response(cached, {
        status: 200,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "X-Cache": "HIT",
        },
      });
    }
  }

  // 2. Per-IP sliding minute rate limit to protect the free 2-vCPU backend.
  const clientIp = request.headers.get("CF-Connecting-IP") ?? "unknown";
  const allowed = await checkRateLimit(env, clientIp);
  if (!allowed) {
    return jsonResp(
      { error: "rate_limited", message: "请求太频繁啦，请稍等一分钟后再试。" },
      429,
    );
  }

  // 3. Forward to CPU inference backend (HF Spaces Docker / CF Container).
  const backendBase = (env.BACKEND_URL || "").replace(/\/$/, "");
  if (!backendBase) {
    return jsonResp({ error: "misconfigured", message: "尚未配置 BACKEND_URL。" }, 500);
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 35_000);
  try {
    const upstream = await fetch(`${backendBase}/api/couplet`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        upper,
        reroll,
        avoid: Array.isArray(body.avoid) ? body.avoid.slice(0, 6) : [],
        seed: body.seed ?? null,
      }),
      signal: controller.signal,
    });
    clearTimeout(timer);

    if (upstream.status === 502 || upstream.status === 503 || upstream.status === 504) {
      return jsonResp(
        {
          error: "waking_up",
          message: "免费推理容器正在从休眠唤醒（约 10–25 秒），请稍候自动重试…",
        },
        503,
        { "X-Cache": "MISS" },
      );
    }

    const text = await upstream.text();
    if (!upstream.ok) {
      return new Response(text, {
        status: upstream.status,
        headers: { "Content-Type": "application/json; charset=utf-8", "X-Cache": "MISS" },
      });
    }

    // Cache only verified strict-pass deterministic results so bad outputs never stick.
    if (!reroll && env.COUPLET_CACHE) {
      try {
        const parsed = JSON.parse(text) as { checks?: { strict_pass?: boolean } };
        if (parsed.checks?.strict_pass) {
          const ttl = Number(env.CACHE_TTL_SECONDS ?? "2592000");
          await env.COUPLET_CACHE.put(cacheKey, text, { expirationTtl: ttl });
        }
      } catch {
        // Ignore cache write errors.
      }
    }

    return new Response(text, {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "X-Cache": "MISS",
      },
    });
  } catch {
    clearTimeout(timer);
    return jsonResp(
      {
        error: "waking_up",
        message: "后端响应超时，可能正在冷启动唤醒，请稍候自动重试…",
      },
      503,
      { "X-Cache": "MISS" },
    );
  }
};
