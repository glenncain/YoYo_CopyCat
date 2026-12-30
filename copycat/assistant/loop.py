"""Drive the workbench with the Claude API until the replay is delivered, cancelled or out of budget."""
import logging

import anthropic

from copycat.assistant import guide, settings
from copycat.assistant.workbench import Workbench, definitions

MAX_TURNS = 120
MAX_TOKENS = 64_000
LANGUAGES = {"zh": "Simplified Chinese", "en": "English"}
STAGES = dict(view_frames="查看原片", inspect_candidates="核对候选轨迹", read_guide="查阅分析规则",
              get_schema="查阅分析规则", save_observations="记录可见绳线", save_project="编写绳路假设",
              edit_project="修订绳路假设", solve="求解并复核回放", inspect_motion="检查求解结果", finish="整理结果")


class AssistantError(ValueError):
    """A failure the person can act on. `detail` keeps the provider's own words."""
    def __init__(self, message, detail=None):
        super().__init__(message)
        self.detail = detail


class Cancelled(AssistantError):
    pass


def client(key):
    if not key:
        raise AssistantError("请先在 AI 设置中填写 Claude API Key")
    return anthropic.Anthropic(api_key=key, max_retries=4)


def explain(error):
    """Most specific first. The key is never part of these messages."""
    detail = getattr(error, "message", None) or str(error)
    if isinstance(error, anthropic.AuthenticationError):
        return AssistantError("Claude API Key 无效，请在 AI 设置中更新")
    if isinstance(error, anthropic.PermissionDeniedError):
        return AssistantError("此 API Key 没有使用该模型的权限", detail)
    if isinstance(error, anthropic.NotFoundError):
        return AssistantError("此 API Key 无法使用所选模型", detail)
    if isinstance(error, anthropic.RateLimitError):
        return AssistantError("Claude API 请求过于频繁，请稍后重试", detail)
    if isinstance(error, anthropic.APIConnectionError):
        return AssistantError("无法连接 Claude API，请检查网络")
    return AssistantError("Claude API 请求失败", detail)


def verify(key, model):
    """Check the key and its model access. This request is free."""
    try:
        client(key).with_options(timeout=20, max_retries=1).models.retrieve(model)
    except anthropic.APIError as error:
        raise explain(error) from error


def respond(api, model, messages, tools, system, cancelled):
    """One streamed response. Unparseable tool JSON has no tool_use id to answer, so ask again."""
    for attempt in range(3):
        try:
            with api.beta.messages.stream(
                model=model, max_tokens=MAX_TOKENS, tools=tools, messages=messages,
                system=[dict(type="text", text=system, cache_control={"type": "ephemeral"})],
                cache_control={"type": "ephemeral"}, output_config={"effort": "medium"},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            ) as stream:
                for _ in stream:
                    if cancelled():
                        raise Cancelled("已取消 AI 精修")
                return stream.get_final_message()
        except AssistantError:
            raise
        except ValueError:
            if attempt == 2:
                raise AssistantError("Claude 返回了无法读取的内容，请重试") from None
            logging.warning("Unreadable tool input, asking again")


def run_tools(bench, response, report):
    results = []
    for block in response.content:
        if block.type != "tool_use":
            continue
        report(STAGES.get(block.name, "正在分析"))
        try:
            content, failed = bench.call(block.name, block.input), False
        except Exception as error:
            # Usually a problem in the calibration that the model can fix. Never lose a paid run to one tool.
            logging.info("Tool %s failed", block.name, exc_info=type(error) is not ValueError)
            content, failed = f"{type(error).__name__}: {error}"[:6000], True
        results.append(dict(type="tool_result", tool_use_id=block.id, content=content, is_error=failed))
    return results


def refine(video, division, folder, *, key, model, budget, language="zh", report=lambda **k: None,
           cancelled=lambda: False):
    """Return dict(clip, summary, complete, cost, model). Raises AssistantError when there is nothing to deliver."""
    api = client(key)

    def prepared(value):
        if cancelled():
            raise Cancelled("已取消 AI 精修")
        report(progress=max(1, value//5), stage="追踪人体、手指和球位", cost=0.)
    bench = Workbench(video, division, folder, prepared)
    tools, system = definitions(), guide.system()
    task = (f"Analyse this video and deliver its replay. Write the replay name, step titles, step notes and the "
            f"finish summary in {LANGUAGES[language]}. Evidence fields may be in any language.")
    # The conversation is append-only: later thinking blocks and the cache both depend on the earlier turns.
    messages = [dict(role="user", content=[*bench.overview(), dict(type="text", text=task)])]
    spent, warned, reminded, reason = 0., False, False, None

    def update(stage):
        report(progress=min(95, 20+round(75*min(1, spent/budget))), stage=stage, cost=round(spent, 2))

    for _ in range(MAX_TURNS):
        update("Claude 正在分析")
        if cancelled():
            raise Cancelled("已取消 AI 精修")
        try:
            response = respond(api, model, messages, tools, system, cancelled)
        except anthropic.APIError as error:
            if not bench.attempts:
                raise explain(error) from error
            logging.warning("Claude API stopped after a solve: %s", error)
            reason = str(explain(error))
            break
        spent += settings.cost(response.usage, response.model)
        # Tool calls are complete only when the model stopped in order to use them.
        if response.stop_reason not in ("tool_use", "end_turn"):
            logging.warning("Claude stopped: %s", response.stop_reason)
            reason = "Claude 提前停止了分析"
            break
        messages.append(dict(role="assistant", content=response.content))
        if response.stop_reason == "end_turn":
            if reminded:
                reason = "Claude 提前停止了分析"
                break
            reminded = True
            messages.append(dict(role="user", content="The work ends only when you call finish with a solved attempt. "
                                                      "Continue, or call finish now."))
            continue
        results = run_tools(bench, response, update)
        if bench.delivered:
            break
        if spent >= budget:
            reason = "已达到费用上限"
            break
        if not warned and spent >= budget*.75:
            warned = True
            results.append(dict(type="text", text="Three quarters of the spending limit is used. Fix only what "
                                                  "matters most, then call finish."))
        messages.append(dict(role="user", content=results))
    else:
        reason = "已达到分析步数上限"
    if not bench.delivered:
        if not bench.attempts:
            raise AssistantError((reason or "Claude 提前停止了分析")+"，尚未得到可用回放")
        bench.delivered = dict(clip=bench.attempts[-1]["clip"], summary=reason, complete=False)
    return dict(bench.delivered, cost=round(spent, 2), model=model)
