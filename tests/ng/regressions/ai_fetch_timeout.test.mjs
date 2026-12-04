// ComfyUI frontend 1.58 gives every api.fetchApi() call a 60 s limit unless it passes `timeoutMs`, and aborts with
// "Fetch timeout". An AI action keeps one request open for the whole answer, so a thinking model behind LocalAI was
// cut off on the page while the server went on waiting for it, whatever the AI Loader's Timeout said (2026-12-04).
// AI requests and lyrics timing switch that limit off: the server stops each provider call after the Loader's Timeout,
// and Cancel still aborts through the signal.
import test from "node:test";
import assert from "node:assert/strict";
import { installDom } from "../js/fake_dom.mjs";

installDom();
const { request } = await import("../../../js/ng/ng_widgets.js");
const { aiAction } = await import("../../../js/ng/ng_ai_request.js");

function fakeApi() {
  const calls = [];
  return { calls, fetchApi: async (path, options) => { calls.push({ path, options }); return { json: async () => ({ ok: true }) }; } };
}

test("an AI action asks the frontend for no fetch time limit", async () => {
  for (const action of ["analyze", "direct", "write", "build", "storyboard"]) {
    const api = fakeApi(), signal = new AbortController().signal;
    await aiAction({}, api, action, { provider: { source: "api", timeout_seconds: 600 } }, signal);
    assert.equal(api.calls.length, 1);
    assert.ok("timeoutMs" in api.calls[0].options, `${action}: timeoutMs must be passed`);
    assert.equal(api.calls[0].options.timeoutMs, null, `${action}: null switches the frontend's limit off`);
    assert.equal(api.calls[0].options.signal, signal, `${action}: Cancel still aborts the request`);
  }
});

test("an ordinary request keeps the frontend's default limit", async () => {
  const api = fakeApi();
  await request(api, "/ng/plan", { director: {} });
  await request(api, "/ng/presets?media=image");
  assert.ok(api.calls.every(({ options }) => !("timeoutMs" in options)), "nothing but the slow calls changes the default");
});
