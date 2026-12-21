| Model | Training on EICD | Macro-F1(9) | Accuracy | INVALID answers | ms/item |
|---|---|---|---|---|---|
| Qwen2.5-0.5B + LoRA | LoRA on EICD | 0.3459 | 0.7634 | n/a (classification head) | 4.5 |
| Qwen2.5-1.5B + LoRA | LoRA on EICD | 0.5033 | 0.8196 | n/a (classification head) | 14.5 |
| Qwen2.5-0.5B-Instruct, zero-shot | none (prompt) | 0.1938 | 0.6941 | 3 | 353.6 |
| Qwen2.5-0.5B-Instruct, 16-shot | none (prompt) | 0.2064 | 0.6420 | 17 | 446.5 |
| Qwen2.5-1.5B-Instruct, zero-shot | none (prompt) | 0.2760 | 0.6640 | 73 | 1072.8 |
| Qwen2.5-1.5B-Instruct, 16-shot | none (prompt) | 0.2979 | 0.7013 | 9 | 1414.4 |
| Claude, 16-shot | none (prompt) | 0.6143 | 0.8014 | 0 | 1201.4 |
