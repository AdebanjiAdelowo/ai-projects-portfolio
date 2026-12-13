# AI Projects

**Author:** Adebanji Oluwatimileyin Adelowo  
**GitHub:** [AdebanjiAdelowo](https://github.com/AdebanjiAdelowo)

Nine projects across language models, generative AI and computer vision. Each one has its own repository with code, tests, results and commit history.

## Language models

| Project | What it does | Measured result |
|---|---|---|
| [Financial Sentiment Distillation](https://github.com/AdebanjiAdelowo/financial-sentiment-distillation) | Compresses FinBERT by layer dropping and knowledge distillation | Student is 19.4% smaller and 1.46 times faster at batch size 32 on a T4, with external accuracy of 0.730 against 0.725 for the teacher. Distillation showed no advantage over ordinary fine-tuning |
| [Enterprise NL2SQL](https://github.com/AdebanjiAdelowo/enterprise-nl2sql) | Translates business questions into SQL in two stages | A local Llama 3.2 3B model with the full schema answered 9 of 20 held-out Chinook questions correctly. The two-stage OpenAI pipeline was not part of this test |
| [Medical RAG Assistant](https://github.com/AdebanjiAdelowo/medical-rag-assistant) | Answers medical questions with retrieval-augmented generation | Hybrid retrieval reached nDCG@10 of 0.453 against 0.259 for BM25 on 39 LiveQA questions. Generated answers were not evaluated |
| [LLM Summarization Evaluation](https://github.com/AdebanjiAdelowo/llm-summarization-evaluation) | Compares T5 summarizers with a Lead-3 baseline on CNN/DailyMail | T5-base scored 38.45 ROUGE-Lsum against 36.33 for Lead-3 on 500 frozen articles |
| [LoRA and QLoRA Comparison](https://github.com/AdebanjiAdelowo/llama-lora-qlora-comparison) | Trains matched adapters on Llama 3.2 1B Instruct | Held-out perplexity of 11.44 for LoRA and 11.84 for QLoRA, with 11.27 GB and 4.92 GB of peak training memory. One seed per method |

## Data and risk

| Project | What it does | Measured result |
|---|---|---|
| [Bank Customer Risk Engine](https://github.com/AdebanjiAdelowo/bank-customer-risk-engine) | Predicts loan decisions from text embeddings of synthetic customer profiles | The best raw-field model reached ROC-AUC of 0.996 against 0.813 for the best embedding model. Labels follow a synthetic rule |
| [Data Analyst Agent](https://github.com/AdebanjiAdelowo/data-analyst-agent) | Answers plain English questions about tabular data | The rule-based baseline answered 44 of 45 held-out tasks correctly. The LangChain agent was not evaluated |

## Computer vision and image generation

| Project | What it does | Measured result |
|---|---|---|
| [SDXL Eyewear LoRA](https://github.com/AdebanjiAdelowo/sdxl-eyewear-lora) | Adapts SDXL to one pair of sunglasses from four photographs | Mean CLIP text-image cosine rose from 0.285 to 0.351 over six matched pairs. Visual review found only partial identity retention |
| [Product Image Segmentation](https://github.com/AdebanjiAdelowo/product-image-segmentation) | Removes product backgrounds with BiRefNet behind a FastAPI service | The GrabCut baseline reached IoU of 0.784 on 120 product masks. BiRefNet was not scored on this set |

The projects use different data and protocols, so results should not be compared across them. Each repository documents its protocol, uncertainty and limitations.

## Earlier history

The projects were first developed together in this repository. The [last combined version](https://github.com/AdebanjiAdelowo/ai-projects-portfolio/tree/8f43c49) remains available, and commit hashes quoted in result records refer to this repository's history. Cross-project audit records are in [docs/audits](docs/audits).

## License

The code is released under the [MIT License](LICENSE). Datasets, images and model weights keep their own licences.
