import json
import logging
from typing import Any, Dict

from app.agents.prompts.specialist_prompts import SPECIALIST_SYSTEM_PROMPT
from app.agents.supervisor import clean_json_text
from app.core.config import settings
from app.providers import get_default_provider
from app.tools.predictive_ml import FEATURE_NAMES
from app.tools.registry import invoke_tool

logger = logging.getLogger(__name__)

# Bounded tool set constant per coding style
ALLOWED_TOOLS = [
    "db_query",
    "file_read",
    "file_write",
    "predict_risk",
    "list_ml_models",
    "get_ml_model_schema",
    "predict_with_ml_model",
    "compare_ml_models",
]
SPECIALIST_NAME = "data_analysis"

class DataAnalysisSpecialist:
    """
    Data Analysis Specialist Agent.
    Allowed tools: db_query, file_read, file_write, predict_risk
    """

    def __init__(self):
        self.provider = get_default_provider()

    async def execute(
        self,
        subtask_input: Dict[str, Any],
        expected_schema: Dict[str, Any],
        feedback_history: str = "",
        max_steps: int = 5,
        subtask_id: str = "",
        task_id: str = ""
    ) -> tuple[Dict[str, Any], int, int]:
        """
        Execute subtask using a ReAct loop with allowed tools.
        """
        total_in_tokens = 0
        total_out_tokens = 0

        system_instruction = SPECIALIST_SYSTEM_PROMPT.format(
            specialist_name="Data Analysis",
            subtask_input=json.dumps(subtask_input, indent=2),
            feedback_history=feedback_history or "None"
        )

        system_instruction += f"\n\nYou have access to the following tools: {', '.join(ALLOWED_TOOLS)}.\n"
        system_instruction += (
            "\nWhen using 'predict_risk', pass a 'features' object with numeric values for: "
            + ", ".join(FEATURE_NAMES)
            + ".\n"
        )
        system_instruction += """
Real-data model workflow:
1. Use list_ml_models to discover the synthetic demo and registered real-data models.
2. Use get_ml_model_schema with the chosen model_id before requesting or submitting features.
3. Ask the user for any missing feature values. Never invent, guess, or impute model inputs.
4. Use predict_with_ml_model with the exact model_id and a complete features object.
5. If validation returns missing_features or invalid_features, request corrections instead of predicting.
6. Use compare_ml_models for model comparison. Keep synthetic demo metrics separate from real-data metrics.
7. Never fabricate churn probabilities, metrics, or model names. Report the tool's real output and explain its limitations.
The existing 'predict_risk' tool remains available for the separate synthetic demo model.
"""
        system_instruction += """To call a tool, output a JSON object matching this schema:
{
  "thought": "reasoning for calling the tool",
  "tool_call": {
    "name": "tool_name",
    "arguments": { ... }
  }
}

When you are ready to provide the final answer, output a JSON object matching this schema:
{
  "thought": "reasoning for final answer",
  "final_answer": { ... }
}
Make sure final_answer strictly conforms to this expected output schema:
""" + json.dumps(expected_schema, indent=2)

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": f"Begin your task now. Your subtask input is:\n{json.dumps(subtask_input, indent=2)}"}
        ]

        model = settings.DEFAULT_MODEL_GEMINI if settings.GEMINI_API_KEY or settings.MOCK_PROVIDERS else settings.DEFAULT_MODEL_CLAUDE

        from app.observability.cost import calculate_span_cost
        from app.observability.tracing import get_tracer
        tracer = get_tracer()

        for step in range(max_steps):
            logger.info(f"Data Analysis specialist step {step+1}/{max_steps}...")
            span_attrs = {
                "span_type": "llm_call",
                "actor": "specialist:data_analysis",
                "model": model
            }
            if task_id:
                span_attrs["task_id"] = str(task_id)
            if subtask_id:
                span_attrs["subtask_id"] = str(subtask_id)

            with tracer.start_as_current_span(
                "llm_call",
                attributes=span_attrs
            ) as span:
                response, in_t, out_t = await self.provider.chat_completion(
                    model=model,
                    messages=messages
                )
                cost = calculate_span_cost(model, in_t, out_t)
                if span and hasattr(span, "set_attribute"):
                    span.set_attribute("tokens_in", in_t)
                    span.set_attribute("tokens_out", out_t)
                    span.set_attribute("cost_usd", cost)
                    span.set_attribute("payload", {"messages": messages, "response": response})

            total_in_tokens += in_t
            total_out_tokens += out_t

            try:
                cleaned_response = clean_json_text(response)
                parsed = json.loads(cleaned_response)

                # Check for tool call
                if "tool_call" in parsed and parsed["tool_call"]:
                    tool_name = parsed["tool_call"]["name"]
                    arguments = parsed["tool_call"].get("arguments", {})

                    if tool_name not in ALLOWED_TOOLS:
                        tool_result = f"Error: Tool '{tool_name}' is not in your allowed tool list: {ALLOWED_TOOLS}."
                    else:
                        logger.info(f"Data Analysis specialist invoking tool: {tool_name} with {arguments}")
                        tool_result_data = await invoke_tool(
                            tool_name,
                            SPECIALIST_NAME,
                            arguments,
                            subtask_id=subtask_id,
                            task_id=task_id
                        )
                        tool_result = json.dumps(tool_result_data)

                    messages.append({"role": "assistant", "content": response})
                    messages.append({
                        "role": "user",
                        "content": f"Tool '{tool_name}' returned: {tool_result}"
                    })

                # Check for final answer
                elif "final_answer" in parsed:
                    logger.info("Data Analysis specialist completed successfully with final_answer.")
                    return parsed["final_answer"], total_in_tokens, total_out_tokens

                else:
                    logger.warning("Data Analysis specialist response didn't contain tool_call or final_answer.")
                    messages.append({"role": "assistant", "content": response})
                    messages.append({
                        "role": "user",
                        "content": "Your response must contain either 'tool_call' or 'final_answer' in valid JSON format."
                    })

            except Exception as e:
                logger.error(f"Error parsing Data Analysis specialist output: {str(e)}. Raw: {response}")
                messages.append({"role": "assistant", "content": response})
                messages.append({
                    "role": "user",
                    "content": f"Error parsing your JSON output: {str(e)}. Please output valid JSON matching the format instructions."
                })

        logger.warning(f"Data Analysis specialist reached max steps ({max_steps}) without returning final answer.")
        return {"error": "Max steps reached without output."}, total_in_tokens, total_out_tokens
