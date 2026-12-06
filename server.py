import os
import json
import datetime

from flask import Flask, request, Response, jsonify, send_from_directory
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__, static_folder=None)


@app.get("/")
def index():
	return send_from_directory(BASE_DIR, "index.html")


def build_messages(system_prompt, history, user_input, memory):
	msgs = []
	if system_prompt and system_prompt.strip():
		msgs.append({"role": "system", "content": system_prompt})
	if memory and history:
		for m in history:
			role = m.get("role")
			content = m.get("content")
			if role in ("user", "assistant") and content is not None:
				msgs.append({"role": role, "content": content})
	msgs.append({"role": "user", "content": user_input})
	return msgs


def write_output_file(model, temperature, finish_reason, usage, content):
	ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
	fname = f"deepseek_{ts}.txt"
	path = os.path.join(OUTPUT_DIR, fname)
	with open(path, "w", encoding="utf-8") as f:
		f.write("-" * 50 + "\n")
		f.write(f"时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
		f.write(f"模型：{model}\n")
		f.write(f"温度：{temperature}\n")
		f.write(f"结束原因：{finish_reason}\n")
		f.write(f"用量：{usage}\n")
		f.write("-" * 50 + "\n\n")
		f.write(content or "")
		f.write("\n")
	return fname


def sse(obj):
	return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


@app.post("/api/chat")
def chat():
	try:
		data = request.get_json(force=True) or {}
	except Exception:
		return jsonify({"error": "invalid json"}), 400

	api_key = (data.get("api_key") or "").strip()
	if not api_key:
		return jsonify({"error": "缺少 API Key"}), 400

	model        = data.get("model") or "deepseek-chat"
	temperature  = float(data.get("temperature", 1.0))
	max_tokens   = int(data.get("max_tokens", 4096))
	stream       = bool(data.get("stream", False))
	save_file    = bool(data.get("save_file", False))
	memory       = bool(data.get("memory", False))
	system_prompt = data.get("system_prompt") or ""
	user_input   = data.get("user_input") or ""
	history      = data.get("history") or []

	if not user_input.strip():
		return jsonify({"error": "user_input 为空"}), 400

	messages = build_messages(system_prompt, history, user_input, memory)
	client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

	# ---------------- 非流式 ----------------
	if not stream:
		try:
			resp = client.chat.completions.create(
				model=model,
				messages=messages,
				temperature=temperature,
				max_tokens=max_tokens,
				stream=False,
			)
			choice = resp.choices[0]
			content = getattr(choice.message, "content", None) or ""
			reasoning = getattr(choice.message, "reasoning_content", None) or ""
			usage = {}
			if getattr(resp, "usage", None):
				try:
					usage = resp.usage.model_dump()
				except Exception:
					usage = dict(resp.usage)

			out = {
				"content": content,
				"reasoning": reasoning,
				"finish_reason": choice.finish_reason,
				"model": getattr(resp, "model", model),
				"usage": usage,
			}
			if save_file:
				try:
					out["file"] = write_output_file(
						out["model"], temperature, choice.finish_reason, usage, content
					)
				except Exception as e:
					out["file_error"] = str(e)
			return jsonify(out)
		except Exception as e:
			return jsonify({"error": str(e)}), 500

	# ---------------- 流式 (SSE) ----------------
	def generate():
		content_parts, reasoning_parts = [], []
		usage, finish_reason, model_name = {}, None, model
		try:
			kwargs = dict(
				model=model, messages=messages,
				temperature=temperature, max_tokens=max_tokens, stream=True,
			)
			try:
				stream_resp = client.chat.completions.create(
					**kwargs, stream_options={"include_usage": True}
				)
			except Exception as e:
				# 个别兼容层不支持 stream_options，回退一次
				if "stream_options" in str(e).lower():
					stream_resp = client.chat.completions.create(**kwargs)
				else:
					raise

			for chunk in stream_resp:
				if getattr(chunk, "model", None):
					model_name = chunk.model

				if getattr(chunk, "usage", None):
					try:
						usage = chunk.usage.model_dump()
					except Exception:
						usage = dict(chunk.usage)

				if not chunk.choices:
					continue

				ch = chunk.choices[0]
				if getattr(ch, "finish_reason", None):
					finish_reason = ch.finish_reason

				delta = ch.delta
				rc = getattr(delta, "reasoning_content", None)
				if rc:
					reasoning_parts.append(rc)
					yield sse({"type": "reasoning", "content": rc})

				c = getattr(delta, "content", None)
				if c:
					content_parts.append(c)
					yield sse({"type": "content", "content": c})

			content = "".join(content_parts)
			reasoning = "".join(reasoning_parts)

			done = {
				"type": "done",
				"content": content,
				"reasoning": reasoning,
				"finish_reason": finish_reason,
				"model": model_name,
				"usage": usage,
			}
			if save_file:
				try:
					done["file"] = write_output_file(
						model_name, temperature, finish_reason, usage, content
					)
				except Exception as e:
					done["file_error"] = str(e)
			yield sse(done)
		except Exception as e:
			yield sse({"type": "error", "message": str(e)})

	return Response(
		generate(),
		mimetype="text/event-stream",
		headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
	)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))   # HuggingFace
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
