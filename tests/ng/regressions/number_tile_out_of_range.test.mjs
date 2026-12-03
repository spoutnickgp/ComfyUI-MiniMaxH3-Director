// A number tile dropped every keystroke outside its widget's range without a word. Typing 16384 into the AI Loader's
// Max tokens (max 8192) showed 16384 while the widget kept 1638, the last valid prefix; part writing then raised that
// to its 2048 floor, so the request said 2048 whatever the tile showed (2026-12-04).
import test from "node:test";
import assert from "node:assert/strict";
import { installDom } from "../js/fake_dom.mjs";

installDom();
const { control } = await import("../../../js/ng/ng_editor_fields.js");

function tile(value = 512) {
  const widget = { name: "max_tokens", value, options: { min: 64, max: 8192 } };
  const node = { widgets: [widget], inputs: [] };
  const { field } = control(node, "max_tokens", "Max tokens", { number: true, tile: true, icon: "hash" });
  document.activeElement = field;
  const type = (text) => { for (let i = 1; i <= text.length; i++) { field.value = text.slice(0, i); field.oninput(); } };
  const commit = () => { field.onchange?.(); document.activeElement = null; };
  return { widget, field, type, commit };
}

test("a number above the widget's maximum is stored as the maximum once committed, and the tile shows it", () => {
  const t = tile();
  t.type("16384");
  t.commit();
  assert.equal(t.widget.value, 8192, "the stored value is the nearest one the widget accepts, not a typed prefix");
  assert.equal(String(t.field.value), "8192", "the tile shows what is stored");
});

test("a number below the widget's minimum is stored as the minimum once committed", () => {
  const t = tile();
  t.type("8");
  t.commit();
  assert.equal(t.widget.value, 64);
  assert.equal(String(t.field.value), "64");
});

test("a number in range is stored as typed", () => {
  const t = tile();
  t.type("4096");
  t.commit();
  assert.equal(t.widget.value, 4096);
  assert.equal(String(t.field.value), "4096");
});

test("an emptied tile goes back to the stored value instead of showing nothing", () => {
  const t = tile(1024);
  t.field.value = ""; t.field.oninput();
  t.commit();
  assert.equal(t.widget.value, 1024);
  assert.equal(String(t.field.value), "1024");
});
