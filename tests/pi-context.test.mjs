import test from "node:test";
import assert from "node:assert/strict";
import install, {compactTools} from "../mn5-context.ts";

const model = { provider: "mn5", id: "nemochonk-nano" };
function setup() {
  const handlers = {};
  const sent = [];
  install({
    on: (name, fn) => { handlers[name] = fn; },
    sendMessage: (...args) => sent.push(args),
  });
  const ctx = { model, isIdle: () => false, hasPendingMessages: () => false };
  const emit = (name, data = {}) => handlers[name](data, ctx);
  const end = (reason = "length", content = []) => emit("agent_end", { messages: [
    { role: "assistant", provider: model.provider, model: model.id, stopReason: reason, content },
  ] });
  const compact = (reason = "threshold", willRetry = false) =>
    emit("session_compact", {reason, willRetry});
  return { sent, ctx, emit, end, compact };
}

test("shorten only old read and bash text, retaining history and recent data", () => {
  const messages = Array.from({length: 50}, (_, i) => ({
    role: "toolResult", toolName: i % 2 ? "bash" : "read", toolCallId: String(i),
    content: [{type: "text", text: "start" + "😀".repeat(20000) + "end"}, {type: "image"}],
  }));
  const original = structuredClone(messages);
  const result = compactTools(messages);
  assert.deepEqual(original, messages);
  assert.deepEqual(result.slice(-2), messages.slice(-2));
  assert.deepEqual(result.map(m => m.toolCallId), messages.map(m => m.toolCallId));
  assert.ok(result.every(m => m.content[1].type === "image" && m.content[0].text.isWellFormed()));
  assert.ok(result.reduce((n, m) => n + m.content[0].text.length, 0) < 310000);
  assert.match(result[0].content[0].text, /^start.*MN5 shortened.*end$/s);
  assert.match(result.at(-3).content[0].text, /^start.*MN5 shortened.*end$/s);
  for (const msg of [{role: "user"}, {role: "assistant"}, {role: "toolResult", toolName: "edit"}]) {
    assert.equal(compactTools([msg, ...messages])[0], msg);
  }
});

test("at most one continuation per user request", () => {
  const { sent, emit, end, compact } = setup();
  end(); compact();
  emit("message_start", {message: {role: "custom"}});
  end(); compact();
  assert.equal(sent.length, 1);
  assert.equal(sent[0][1].deliverAs, "followUp");
  emit("message_start", {message: {role: "user"}});
  end(); compact();
  assert.equal(sent.length, 2);
});

test("no continuation on completed, aborted, pending or already retried turns", () => {
  const { sent, ctx, emit, end, compact } = setup();
  for (const reason of ["stop", "error", "aborted", "toolUse"]) {
    end(reason); compact();
  }
  end("length", [{type: "toolCall"}]); compact();
  end(); compact("manual");
  end(); compact("overflow", true);
  end(); compact("threshold", true);
  end(); emit("agent_settled"); compact();
  ctx.hasPendingMessages = () => true;
  end(); compact();
  ctx.hasPendingMessages = () => false;
  ctx.isIdle = () => true;
  end(); compact();
  ctx.isIdle = () => false;
  ctx.model = {...model, provider: "other"};
  assert.equal(emit("context", {messages: []}), undefined);
  end(); compact();
  assert.equal(sent.length, 0);
});
