"""Claude as the PGKD teacher: given the student's errors and dev report, generate new
labelled item names."""
import json
import re
import time

import anthropic

INPUT_USD_PER_1M = 3.0
OUTPUT_USD_PER_1M = 15.0


def format_samples(samples, with_pred=False):
    if not samples:
        return "(none)"
    if with_pred:
        return "\n".join(f'- item_name: "{s["item_name"]}", true_label: "{s["category"]}", '
                         f'student_predicted_label: "{s["predicted_category"]}"' for s in samples)
    return "\n".join(f'- item_name: "{s["item_name"]}", label: "{s["category"]}"' for s in samples)


def format_names(names, max_shown=200):
    return ", ".join(f'"{n}"' for n in names[-max_shown:]) if names else "(none)"


def parse_json_list(text):
    text = re.sub(r"```$", "", re.sub(r"^```(json)?", "", text.strip()).strip()).strip()
    if not text.startswith("["):
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m:
            text = m.group(0)
    return json.loads(text)


class ClaudeTeacher:
    def __init__(self, model, template_path):
        self.model = model
        with open(template_path, encoding="utf-8") as f:
            self.template = f.read()
        self.client = anthropic.Anthropic()
        self.total_usd = 0.0

    def build_prompt(self, taxonomy_block, few_shot, batch_size, dev_report, correct, incorrect, hard_negative,
                     already_generated):
        return self.template.format(
            taxonomy_block=taxonomy_block,
            few_shot_block=format_samples(few_shot),
            batch_size=batch_size,
            classification_report=dev_report,
            correct_block=format_samples(correct, with_pred=True),
            incorrect_block=format_samples(incorrect, with_pred=True),
            hard_negative_block=format_samples(hard_negative, with_pred=True),
            already_generated_block=format_names(already_generated),
        )

    def _log_usage(self, resp, max_tokens):
        u = resp.usage
        cost = u.input_tokens / 1e6 * INPUT_USD_PER_1M + u.output_tokens / 1e6 * OUTPUT_USD_PER_1M
        self.total_usd += cost
        print(f"[teacher] in={u.input_tokens} out={u.output_tokens} (max_tokens={max_tokens}, "
              f"stop={resp.stop_reason}) cost=${cost:.4f} running_total=${self.total_usd:.4f}")

    def generate(self, valid_categories, batch_size, max_retries=3, **prompt_parts):
        """Returns up to batch_size {"item_name", "category"} records with a valid category;
        an empty list if every attempt fails."""
        prompt = self.build_prompt(batch_size=batch_size, **prompt_parts)
        max_tokens = max(5000, (batch_size * 90 + 800) * 2)
        last_err = None
        for attempt in range(max_retries):
            try:
                resp = self.client.messages.create(model=self.model, max_tokens=max_tokens,
                                                   messages=[{"role": "user", "content": prompt}])
                self._log_usage(resp, max_tokens)
                if resp.stop_reason == "max_tokens":
                    last_err = RuntimeError(f"response truncated at max_tokens={max_tokens}")
                    max_tokens = int(max_tokens * 1.7)
                    continue
                text = "".join(b.text for b in resp.content if b.type == "text")
                cleaned = []
                for d in parse_json_list(text):
                    name, cat = str(d.get("item_name", "")).strip(), str(d.get("category", "")).strip()
                    if name and cat in valid_categories:
                        cleaned.append({"item_name": name, "category": cat})
                if cleaned:
                    return cleaned[:batch_size]
                last_err = RuntimeError("no valid samples")
            except Exception as e:
                last_err = e
                time.sleep(2 * (attempt + 1))
        print(f"[teacher] generation failed: {last_err}")
        return []