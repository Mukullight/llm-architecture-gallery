# LLM Architecture Gallery — chronological index

One folder per architecture in Sebastian Raschka's [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/), sorted from the oldest release to the newest (152 architectures, 2019-11-05 → 2026-12-25).

**Browse it as a release calendar:** https://mukullight.github.io/llm-architecture-gallery/ (click a day to open that architecture).

Each folder holds a `README.md` (diagram, specs, training facts, a math overview of every layer, links) and a `metadata.json` with the same data.

All content and diagrams are by Sebastian Raschka; this repo is an unofficial index that links back to the original. Folder names are `NNN_release-date_slug`, so they list in release order.

| # | Release date | Architecture | Company | Decoder type | Scale |
|---|---|---|---|---|---|
| 1 | 2019-11-05 | [GPT-2 XL (1.5B)](./001_2019-11-05_gpt-2-xl-1-5b/) | OpenAI | Dense | 1.5B parameters |
| 2 | 2024-04-18 | [Llama 3 (8B)](./002_2024-04-18_llama-3-8b/) | Meta | Dense | 8B parameters |
| 3 | 2024-09-25 | [Llama 3.2 (1B)](./003_2024-09-25_llama-3-2-1b/) | Meta | Dense | 1B parameters |
| 4 | 2024-09-25 | [Llama 3.2 (3B)](./004_2024-09-25_llama-3-2-3b/) | Meta | Dense | 3B parameters |
| 5 | 2024-11-25 | [OLMo 2 (7B)](./005_2024-11-25_olmo-2-7b/) | Ai2 | Dense | 7B parameters |
| 6 | 2024-12-12 | [Phi-4 (14B)](./006_2024-12-12_phi-4/) | Microsoft | Dense | 14B parameters |
| 7 | 2024-12-26 | [DeepSeek V3 (671B)](./007_2024-12-26_deepseek-v3/) | DeepSeek | Sparse MoE | 671B total, 37B active (5.5% active) |
| 8 | 2025-01-20 | [DeepSeek R1 (671B)](./008_2025-01-20_deepseek-r1/) | DeepSeek | Sparse MoE | 671B total, 37B active (5.5% active) |
| 9 | 2025-03-11 | [Gemma 3 (27B)](./009_2025-03-11_gemma-3-27b/) | Google | Dense | 27B parameters |
| 10 | 2025-03-17 | [xLSTM (7B)](./010_2025-03-17_xlstm-7b/) | NXAI | Recurrent | 7B parameters |
| 11 | 2025-03-18 | [Mistral Small 3.1 (24B)](./011_2025-03-18_mistral-small-3-1-24b/) | Mistral AI | Dense | 24B parameters |
| 12 | 2025-04-05 | [Llama 4 Maverick (400B)](./012_2025-04-05_llama-4-maverick/) | Meta | Sparse MoE | 400B total, 17B active (4.3% active) |
| 13 | 2025-04-28 | [Qwen3 (0.6B)](./013_2025-04-28_qwen3-0-6b/) | Alibaba Cloud | Dense | 0.6B parameters |
| 14 | 2025-04-28 | [Qwen3 (235B-A22B)](./014_2025-04-28_qwen3-235b-a22b/) | Alibaba Cloud | Sparse MoE | 235B total, 22B active (9.4% active) |
| 15 | 2025-04-28 | [Qwen3 (30B-A3B)](./015_2025-04-28_qwen3-30b-a3b/) | Alibaba Cloud | Sparse MoE | 30B total, 3B active (10% active) |
| 16 | 2025-04-28 | [Qwen3 (32B)](./016_2025-04-28_qwen3-32b/) | Alibaba Cloud | Dense | 32B parameters |
| 17 | 2025-04-28 | [Qwen3 (4B)](./017_2025-04-28_qwen3-4b/) | Alibaba Cloud | Dense | 4B parameters |
| 18 | 2025-04-28 | [Qwen3 (8B)](./018_2025-04-28_qwen3-8b/) | Alibaba Cloud | Dense | 8B parameters |
| 19 | 2025-06-19 | [SmolLM3 (3B)](./019_2025-06-19_smollm3-3b/) | Hugging Face | Dense | 3B parameters |
| 20 | 2025-07-10 | [Kimi K2 (1T)](./020_2025-07-10_kimi-k2/) | Moonshot AI | Sparse MoE | 1T total, 32B active (3.2% active) |
| 21 | 2025-07-28 | [GLM-4.5 (355B)](./021_2025-07-28_glm-4-5-355b/) | Z.ai | Sparse MoE | 355B total, 32B active (9% active) |
| 22 | 2025-07-28 | [GLM-4.5-Air (106B)](./022_2025-07-28_glm-4-5-air/) | Z.ai | Sparse MoE | 106B total, 12B active (11.3% active) |
| 23 | 2025-07-31 | [Qwen3 Coder Flash (30B-A3B)](./023_2025-07-31_qwen3-coder-flash-30b-a3b/) | Alibaba Cloud | Sparse MoE | 30B total, 3.3B active (11% active) |
| 24 | 2025-08-04 | [GPT-OSS (120B)](./024_2025-08-04_gpt-oss-120b/) | OpenAI | Sparse MoE | 117B total, 5.1B active (4.4% active) |
| 25 | 2025-08-04 | [GPT-OSS (20B)](./025_2025-08-04_gpt-oss-20b/) | OpenAI | Sparse MoE | 21B total, 3.6B active (17.1% active) |
| 26 | 2025-08-14 | [Gemma 3 (270M)](./026_2025-08-14_gemma-3-270m/) | Google | Dense | 270M parameters |
| 27 | 2025-08-22 | [Grok 2.5 (270B)](./027_2025-08-22_grok-2-5-270b/) | xAI | Sparse MoE | 270B total, 115B active (42.6% active) |
| 28 | 2025-09-09 | [Qwen3 Next (80B-A3B)](./028_2025-09-09_qwen3-next-80b-a3b/) | Alibaba Cloud | Sparse hybrid | 80B total, 3B active (3.8% active) |
| 29 | 2025-10-23 | [MiniMax M2 (230B)](./029_2025-10-23_minimax-m2-230b/) | MiniMax | Sparse MoE | 230B total, 10B active (4.3% active) |
| 30 | 2025-10-29 | [Ouro-Thinking (2.6B)](./030_2025-10-29_ouro-thinking-2-6b/) | ByteDance | Dense | 2.6B parameters |
| 31 | 2025-10-30 | [Kimi Linear (48B-A3B)](./031_2025-10-30_kimi-linear-48b-a3b/) | Moonshot AI | Sparse hybrid | 48B total, 3B active (6.3% active) |
| 32 | 2025-11-20 | [OLMo 3 (32B)](./032_2025-11-20_olmo-3-32b/) | Ai2 | Dense | 32B parameters |
| 33 | 2025-11-20 | [OLMo 3 (7B)](./033_2025-11-20_olmo-3-7b/) | Ai2 | Dense | 7B parameters |
| 34 | 2025-11-26 | [INTELLECT-3 (106B)](./034_2025-11-26_intellect-3/) | Prime Intellect | Sparse MoE | 106B total, 12B active (11.3% active) |
| 35 | 2025-12-01 | [DeepSeek V3.2 (671B)](./035_2025-12-01_deepseek-v3-2/) | DeepSeek | Sparse MoE | 671B total, 37B active (5.5% active) |
| 36 | 2025-12-02 | [Mistral Large 3 (673B)](./036_2025-12-02_mistral-large-3/) | Mistral AI | Sparse MoE | 673B total, 41B active (6.1% active) |
| 37 | 2025-12-04 | [Nemotron 3 Nano (30B-A3B)](./037_2025-12-04_nemotron-3-nano-30b-a3b/) | NVIDIA | Hybrid MoE | 30B total, 3B active (10% active) |
| 38 | 2025-12-16 | [Xiaomi MiMo-V2-Flash (309B)](./038_2025-12-16_xiaomi-mimo-v2-flash-309b/) | Xiaomi | Sparse MoE | 309B total, 15B active (4.9% active) |
| 39 | 2025-12-22 | [GLM-4.7 (355B)](./039_2025-12-22_glm-4-7-355b/) | Z.ai | Sparse MoE | 355B total, 32B active (9% active) |
| 40 | 2026-01-27 | [Arcee AI Trinity Large (400B)](./040_2026-01-27_arcee-ai-trinity-large-400b/) | Arcee AI | Sparse MoE | 400B total, 13B active (3.3% active) |
| 41 | 2026-01-27 | [Kimi K2.5 (1T)](./041_2026-01-27_kimi-k2-5/) | Moonshot AI | Sparse MoE | 1T total, 32B active (3.2% active) |
| 42 | 2026-01-28 | [LongCat-Flash-Lite (68.5B-A3B)](./042_2026-01-28_longcat-flash-lite-68-5b-a3b/) | Meituan | Sparse MoE | 68.5B total, ~3B active avg (4.4% active) |
| 43 | 2026-02-01 | [Step 3.5 Flash (196B)](./043_2026-02-01_step-3-5-flash-196b/) | StepFun | Sparse MoE | 196B total, 11B active (5.6% active) |
| 44 | 2026-02-10 | [Nanbeige 4.1 (3B)](./044_2026-02-10_nanbeige-4-1-3b/) | BOSS Zhipin | Dense | 3B parameters |
| 45 | 2026-02-11 | [GLM-5 (744B)](./045_2026-02-11_glm-5-744b/) | Z.ai | Sparse MoE | 744B total, 40B active (5.4% active) |
| 46 | 2026-02-12 | [MiniMax-M2.5 (230B)](./046_2026-02-12_minimax-m2-5-230b/) | MiniMax | Sparse MoE | 230B total, 10B active (4.3% active) |
| 47 | 2026-02-13 | [Tiny Aya (3.35B)](./047_2026-02-13_tiny-aya-3-35b/) | Cohere | Dense | 3.35B parameters |
| 48 | 2026-02-15 | [Ling 2.5 (1T)](./048_2026-02-15_ling-2-5-1t/) | InclusionAI | Sparse hybrid | 1T total, 63B active (6.3% active) |
| 49 | 2026-02-16 | [Qwen3.5 (397B)](./049_2026-02-16_qwen3-5-397b/) | Alibaba Cloud | Sparse hybrid | 397B total, 17B active (4.3% active) |
| 50 | 2026-03-03 | [Sarvam (105B)](./050_2026-03-03_sarvam-105b/) | Sarvam AI | Sparse MoE | 105B total, 10.3B active (9.8% active) |
| 51 | 2026-03-03 | [Sarvam (30B)](./051_2026-03-03_sarvam-30b/) | Sarvam AI | Sparse MoE | 30B total, 2.4B active (8% active) |
| 52 | 2026-03-11 | [Nemotron 3 Super (120B-A12B)](./052_2026-03-11_nemotron-3-super-120b-a12b/) | NVIDIA | Hybrid MoE | 120B total, 12B active (10% active) |
| 53 | 2026-03-16 | [Mistral Small 4 (119B)](./053_2026-03-16_mistral-small-4/) | Mistral AI | Sparse MoE | 119B total, 6.63B active (5.6% active) |
| 54 | 2026-03-16 | [Nemotron 3 Nano (4B)](./054_2026-03-16_nemotron-3-nano-4b/) | NVIDIA | Dense hybrid | 4B parameters |
| 55 | 2026-03-18 | [MiniMax M2.7 (230B)](./055_2026-03-18_minimax-m2-7-230b/) | MiniMax | Sparse MoE | 230B total, 10B active (4.3% active) |
| 56 | 2026-04-02 | [Gemma 4 (26B-A4B)](./056_2026-04-02_gemma-4-26b-a4b/) | Google | Sparse MoE | 25.2B total, 3.8B active (15.1% active) |
| 57 | 2026-04-02 | [Gemma 4 (31B)](./057_2026-04-02_gemma-4-31b/) | Google | Dense | 30.7B parameters |
| 58 | 2026-04-02 | [Gemma 4 (E2B)](./058_2026-04-02_gemma-4-e2b/) | Google | Dense | 5.1B parameters (2.3B effective) |
| 59 | 2026-04-02 | [Gemma 4 (E4B)](./059_2026-04-02_gemma-4-e4b/) | Google | Dense | 8B parameters (4.5B effective) |
| 60 | 2026-04-07 | [GLM-5.1 (744B)](./060_2026-04-07_glm-5-1/) | Z.ai | Sparse MoE | 744B total, 40B active (5.4% active) |
| 61 | 2026-04-15 | [Qwen3.6 (35B-A3B)](./061_2026-04-15_qwen3-6-35b-a3b/) | Alibaba Cloud | Sparse hybrid | 35B total, 3B active (8.6% active) |
| 62 | 2026-04-20 | [Kimi K2.6 (1T)](./062_2026-04-20_kimi-k2-6/) | Moonshot AI | Sparse MoE | 1T total, 32B active (3.2% active) |
| 63 | 2026-04-22 | [Qwen3.6 (27B)](./063_2026-04-22_qwen3-6-27b/) | Alibaba Cloud | Dense hybrid | 27B parameters |
| 64 | 2026-04-22 | [Xiaomi MiMo-V2.5 (310B)](./064_2026-04-22_xiaomi-mimo-v2-5-310b/) | Xiaomi | Sparse omnimodal MoE | 310B total, 15B active (4.8% active) |
| 65 | 2026-04-22 | [Xiaomi MiMo-V2.5-Pro (1.02T)](./065_2026-04-22_xiaomi-mimo-v2-5-pro-1-02t/) | Xiaomi | Sparse MoE | 1.02T total, 42B active (4.1% active) |
| 66 | 2026-04-23 | [Ling 2.6 (1T)](./066_2026-04-23_ling-2-6-1t/) | InclusionAI | Sparse hybrid | 1T total, 63B active (6.3% active) |
| 67 | 2026-04-23 | [Tencent Hy3-preview (295B-A21B)](./067_2026-04-23_tencent-hy3-preview-295b-a21b/) | Tencent | Sparse MoE | 295B total, 21B active (7.1% active) |
| 68 | 2026-04-24 | [DeepSeek V4-Flash (284B)](./068_2026-04-24_deepseek-v4-flash/) | DeepSeek | Sparse MoE | 284B total, 13B active (4.6% active) |
| 69 | 2026-04-24 | [DeepSeek V4-Pro (1.6T)](./069_2026-04-24_deepseek-v4-pro/) | DeepSeek | Sparse MoE | 1.6T total, 49B active (3.1% active) |
| 70 | 2026-04-28 | [Laguna XS.2 (33B)](./070_2026-04-28_laguna-xs-2/) | Poolside | Sparse MoE | 33B total, 3B active (9.1% active) |
| 71 | 2026-04-29 | [Granite 4.1 (30B)](./071_2026-04-29_granite-4-1-30b/) | IBM | Dense | 30B parameters |
| 72 | 2026-05-06 | [ZAYA1-8B (8.4B)](./072_2026-05-06_zaya1-8b/) | Zyphra | Sparse MoE | 8.4B total, 760M active/token (9% active) |
| 73 | 2026-05-20 | [Command A+ (218B-A25B)](./073_2026-05-20_command-a-218b-a25b/) | Cohere | Sparse MoE | 218B total, 25B active/token (11.5% active) |
| 74 | 2026-05-28 | [LFM2.5 (1.2B)](./074_2026-05-28_lfm2-5-1-2b/) | Liquid AI | Dense hybrid | 1.2B parameters |
| 75 | 2026-05-28 | [LFM2.5 (350M)](./075_2026-05-28_lfm2-5-350m/) | Liquid AI | Dense hybrid | 350M parameters |
| 76 | 2026-05-28 | [LFM2.5 (8B-A1B)](./076_2026-05-28_lfm2-5-8b-a1b/) | Liquid AI | Sparse hybrid | 8.3B total, 1.5B active (18.1% active) |
| 77 | 2026-06-01 | [JetBrains Mellum2 Thinking (12B-A2.5B)](./077_2026-06-01_jetbrains-mellum2-thinking-12b-a2-5b/) | JetBrains | Sparse MoE | 12B total, 2.5B active (20.8% active) |
| 78 | 2026-06-03 | [Gemma 4 (12B)](./078_2026-06-03_gemma-4-12b/) | Google | Dense | 12B parameters |
| 79 | 2026-06-04 | [Nemotron 3 Ultra (550B-A55B)](./079_2026-06-04_nemotron-3-ultra-550b-a55b/) | NVIDIA | Hybrid MoE | 550B total, 55B active (10% active) |
| 80 | 2026-06-05 | [North Mini Code (30B-A3B)](./080_2026-06-05_north-mini-code-30b-a3b/) | Cohere | Sparse MoE | 30B total, 3B active (10% active) |
| 81 | 2026-06-12 | [Kimi K2.7 Code (1T)](./081_2026-06-12_kimi-k2-7-code/) | Moonshot AI | Sparse MoE | 1T total, 32B active (3.2% active) |
| 82 | 2026-06-13 | [MiniMax M3 (428B)](./082_2026-06-13_minimax-m3-428b/) | MiniMax | Sparse MoE | 428B total, 23B active (5.4% active) |
| 83 | 2026-06-15 | [VibeThinker-3B (3B)](./083_2026-06-15_vibethinker-3b/) | Weibo | Dense | 3B parameters |
| 84 | 2026-06-17 | [GLM-5.2 (744B)](./084_2026-06-17_glm-5-2/) | Z.ai | Sparse MoE | 744B total, 40B active (5.4% active) |
| 85 | 2026-07-02 | [Laguna XS 2.1 (33B)](./085_2026-07-02_laguna-xs-2-1/) | Poolside | Sparse MoE | 33B total, 3B active (9.1% active) |
| 86 | 2026-07-10 | [Soofi S (30B-A3B)](./086_2026-07-10_soofi-s-30b-a3b/) | SOOFI Consortium | Hybrid MoE | 31.6B total, 3.2B active (10.1% active) |
| 87 | 2026-07-15 | [Inkling (975B)](./087_2026-07-15_inkling/) | Thinking Machines Lab | Sparse MoE | 975B total, 41B active (4.2% active) |
| 88 | 2026-07-20 | [BTL-3 (27B)](./088_2026-07-20_btl-3-27b/) | Bad Theory Labs | Dense hybrid | 27B base + 934 MB LoRA adapter |
| 89 | 2026-07-21 | [Antares (1B)](./089_2026-07-21_antares-1b/) | Cisco | Dense | 1B parameters |
| 90 | 2026-07-21 | [Laguna S 2.1 (118B)](./090_2026-07-21_laguna-s-2-1/) | Poolside | Sparse MoE | 118B total, 8B active (6.8% active) |
| 91 | 2026-07-21 | [Motif 3 Beta (314B)](./091_2026-07-21_motif-3-beta/) | Motif Technologies | Sparse MoE | 314B total, 13B active (4.1% active) |
| 92 | 2026-07-21 | [Nanbeige 4.2 (3B)](./092_2026-07-21_nanbeige-4-2-3b/) | BOSS Zhipin | Dense | 4B total, 3B non-embedding |
| 93 | 2026-07-22 | [Solar Open 2 (250B)](./093_2026-07-22_solar-open-2/) | Upstage | Sparse hybrid | 250B total, 15B active (6% active) |
| 94 | 2026-07-24 | [Instella-MoE (16B-A3B)](./094_2026-07-24_instella-moe-16b-a3b/) | AMD | Sparse MoE | 16B total, 2.8B active (17.5% active) |
| 95 | 2026-07-27 | [Kimi K3 (2.8T)](./095_2026-07-27_kimi-k3/) | Moonshot AI | Sparse hybrid | 2.8T total, 104B active (3.7% active) |
| 96 | 2026-08-04 | [Ling 3.0 Flash (124B)](./096_2026-08-04_ling-3-0-flash/) | InclusionAI | Sparse hybrid | 124B total, 5.1B active (4.1% active) |
| 97 | 2026-08-10 | [Muse Glimmer (30B)](./097_2026-08-10_muse-glimmer-30b/) | Meta | Dense | 29.6B parameters (including perception encoder) |
| 98 | 2026-08-11 | [Nemotron 3.5 Lightning (30B-A3B)](./098_2026-08-11_nemotron-3-5-lightning-30b-a3b/) | NVIDIA | Hybrid MoE | 30B total, 3B active (10% active) |
| 99 | 2026-08-14 | [Qwen3.8 (27B)](./099_2026-08-14_qwen3-8-27b/) | Alibaba Cloud | Dense hybrid | 27B parameters |
| 100 | 2026-08-23 | [Ornith 1.5 (35B-A3B)](./100_2026-08-23_ornith-1-5-35b-a3b/) | Ornith | Sparse hybrid | 35B total, 3B active (8.6% active) |
| 101 | 2026-08-26 | [GLM-5.3-Flash (320B)](./101_2026-08-26_glm-5-3-flash/) | Z.ai | Sparse hybrid | 320B total, 18B active (5.6% active) |
| 102 | 2026-08-26 | [Qwen3.8-Flash-Next (125B-A6B)](./102_2026-08-26_qwen3-8-flash-next-125b-a6b/) | Alibaba Cloud | Sparse hybrid | 125B core, 6B active (4.8% active); plus 51B n-gram embeddings and 4B MTP |
| 103 | 2026-08-28 | [Tencent Hy4-preview (770B-A49B)](./103_2026-08-28_tencent-hy4-preview-770b-a49b/) | Tencent | Sparse MoE | 770B backbone, 49B active (6.4% active); plus 10B MTP |
| 104 | 2026-09-20 | [Step-5 Preview (600B)](./104_2026-09-20_step-5-preview-600b/) | StepFun | Sparse MoE | 600B total, 27B active (4.5% active) |
| 105 | 2026-09-21 | [AliceAI-Foundation (80B-A3B-Base)](./105_2026-09-21_aliceai-foundation-80b-a3b-base/) | Yandex | Sparse hybrid | 80B total, 3B active (3.8% active) |
| 106 | 2026-09-21 | [Xiaomi MiMo-V2.6-Flash-RL (309B)](./106_2026-09-21_xiaomi-mimo-v2-6-flash-rl-309b/) | Xiaomi | Sparse omnimodal MoE | 309B total, 15B active (4.9% active) |
| 107 | 2026-09-21 | [Xiaomi MiMo-V2.6-Pro-RL (1.02T)](./107_2026-09-21_xiaomi-mimo-v2-6-pro-rl-1-02t/) | Xiaomi | Sparse omnimodal MoE | 1.02T total, 42B active (4.1% active) |
| 108 | 2026-09-23 | [Ember-1 (2.8T)](./108_2026-09-23_ember-1/) | Fireworks AI | Sparse hybrid | 2.8T total, 104B active (3.7% active) |
| 109 | 2026-09-27 | [Naive-N0.5-Flash (309B)](./109_2026-09-27_naive-n0-5-flash-309b/) | NaiveAI | Sparse MoE | 309B total, 15.5B active (5.0% active) |
| 110 | 2026-10-03 | [Kolibri-1 (78B)](./110_2026-10-03_kolibri-1-78b/) | Aleph Alpha | Sparse MoE | 78B total, 3.46B active (4.4% active) |
| 111 | 2026-10-13 | [Ling 3.1 Flash (560B)](./111_2026-10-13_ling-3-1-flash/) | InclusionAI | Sparse hybrid | 560B total, 25B active (4.5% active) |
| 112 | 2026-10-15 | [Muse Spark Open (816B-A42B)](./112_2026-10-15_muse-spark-open-816b-a42b/) | Meta | Sparse MoE | 816B total, 42B active (5.1% active) |
| 113 | 2026-10-15 | [Nemotron 3.5 Super VL (120B-A12B)](./113_2026-10-15_nemotron-3-5-super-vl-120b-a12b/) | NVIDIA | Hybrid MoE | 120B total, 12B active (10% active) |
| 114 | 2026-10-16 | [Dory1.0 (4B)](./114_2026-10-16_dory1-0-4b/) | NVIDIA | Dense | 4B parameters |
| 115 | 2026-10-16 | [Reflection Beam (501B)](./115_2026-10-16_reflection-beam-501b/) | Reflection | Sparse MoE | 501.3B total, 23.4B active (4.7% active) |
| 116 | 2026-10-17 | [DeepSeek-V4.1-Flash-1017 (552B)](./116_2026-10-17_deepseek-v4-1-flash-1017/) | DeepSeek | Sparse MoE (causal encoder-decoder) | 552B backbone + 196B Engram; 8B active prefill, 16B active decode (2.9% of backbone) |
| 117 | 2026-10-18 | [Recursive Flint (40B-A2.5B)](./117_2026-10-18_recursive-flint-40b-a2-5b/) | Recursive | Sparse MoE | 39.8B total, 2.5B active (6.3% active) |
| 118 | 2026-10-19 | [MiniMax M3.1-Flash (428B)](./118_2026-10-19_minimax-m3-1-flash-428b/) | MiniMax | Sparse MoE | 428B total, 23B active (5.4% active) |
| 119 | 2026-10-20 | [Domyn Edge (3.93B)](./119_2026-10-20_domyn-edge-3-93b/) | Domyn | Dense | 3.93B parameters |
| 120 | 2026-10-24 | [Nanbeige 4.3 (33B)](./120_2026-10-24_nanbeige-4-3-33b/) | BOSS Zhipin | Dense | 33B parameters |
| 121 | 2026-10-27 | [LFM3 (1.7B)](./121_2026-10-27_lfm3-1-7b/) | Liquid AI | Dense hybrid | 1.73B parameters |
| 122 | 2026-10-29 | [Mistral Large 4 (1T)](./122_2026-10-29_mistral-large-4/) | Mistral AI | Sparse MoE | 1T total, 52B active (5.2% active) |
| 123 | 2026-11-02 | [LongCat-2.5 (1.6T-A48B)](./123_2026-11-02_longcat-2-5-1-6t-a48b/) | Meituan | Sparse MoE | 1.6T total, ~48B active (3% active) |
| 124 | 2026-11-04 | [Kimi K3.1 Pro (2.8T)](./124_2026-11-04_kimi-k3-1-pro/) | Moonshot AI | Sparse hybrid | 2.8T total, 104B active (3.7% active) |
| 125 | 2026-11-05 | [ERNIE 5.5 Flash Base (280B)](./125_2026-11-05_ernie-5-5-flash-base/) | Baidu | Sparse MoE | 280B total, 14B active (5.0% active) |
| 126 | 2026-11-06 | [Nous Research Arete (27B)](./126_2026-11-06_nous-research-arete-27b/) | Nous Research | Dense hybrid | 27B parameters |
| 127 | 2026-11-12 | [Inkling 2 Small (594B)](./127_2026-11-12_inkling-2-small/) | Thinking Machines Lab | Sparse MoE | 594B total, 17B active (2.9% active) |
| 128 | 2026-11-16 | [Datology XL (30B-A3B)](./128_2026-11-16_datology-xl-30b-a3b/) | DatologyAI | Sparse MoE | 30.4B total, 3.26B active (10.7% active) |
| 129 | 2026-11-16 | [Tencent Hy4-flash (220B-A12B)](./129_2026-11-16_tencent-hy4-flash-220b-a12b/) | Tencent | Sparse MoE | 220B total (155.5B backbone, 63.5B Engram, plus vision encoder and drafter), 11.3B active per text token (5.1% of total, 7.3% of backbone) |
| 130 | 2026-11-17 | [Marin Mochi (535B-A23B)](./130_2026-11-17_marin-mochi-535b-a23b/) | Open Athena | Sparse MoE | 535.48B total, 22.76B active non-embedding (4.3% active) |
| 131 | 2026-11-19 | [Olala v1.0 Mini (7A1B)](./131_2026-11-19_olala-v1-0-mini-7a1b/) | OVHai LLM (OVHcloud) | Hybrid MoE | 6.8B total, ~1B active (~14.7% active) |
| 132 | 2026-11-20 | [Inkling 2 Mini (26.4B)](./132_2026-11-20_inkling-2-mini/) | Thinking Machines Lab | Sparse MoE | 26.4B total, 3.4B unique active (12.9% active), 5.4B weight activations per token |
| 133 | 2026-11-20 | [Tencent Hy4 (770B-A49B)](./133_2026-11-20_tencent-hy4-770b-a49b/) | Tencent | Sparse MoE | 770B backbone, 49B active (6.4% active), plus a 3.3B DFly2 drafter |
| 134 | 2026-11-26 | [GigaChat 4 (708B-A41B)](./134_2026-11-26_gigachat-4-708b-a41b/) | Sber | Sparse hybrid | 708B total, 41B active (5.8% active) |
| 135 | 2026-11-30 | [Olmicro (2.7B)](./135_2026-11-30_olmicro-2-7b/) | Ai2 | Dense hybrid | 2.69B parameters (2.53B non-embedding) |
| 136 | 2026-12-01 | [Amazon Ergo (1.1T-A55B)](./136_2026-12-01_amazon-ergo-1-1t-a55b/) | Amazon | Sparse MoE | 1.1T total, 55B active (5.0% active) |
| 137 | 2026-12-01 | [DR-Tulu2 (4B)](./137_2026-12-01_dr-tulu2-4b/) | Ai2 | Dense hybrid | 4.54B total (including the vision encoder) |
| 138 | 2026-12-01 | [InfiX-V1 (209B-A14B)](./138_2026-12-01_infix-v1-209b-a14b/) | InfiX | Sparse MoE | 209B total, 14B active (6.7% active) |
| 139 | 2026-12-02 | [OpenEuroLLM Prelude (9B)](./139_2026-12-02_openeurollm-prelude-9b/) | OpenEuroLLM | Dense | 9.095B total |
| 140 | 2026-12-03 | [MiniMax M4 (2.74T-A66B)](./140_2026-12-03_minimax-m4-2-74t-a66b/) | MiniMax | Sparse MoE | 2.74T total, 66B active (2.4% active) |
| 141 | 2026-12-03 | [Qwen4 (35B-A3B)](./141_2026-12-03_qwen4-35b-a3b/) | Alibaba Cloud | Sparse hybrid | 35B core, 3B active (8.6% active), plus 20B n-gram embeddings and 2B MTP |
| 142 | 2026-12-14 | [DeepSeek-V4.1-Flash-1214 (552B)](./142_2026-12-14_deepseek-v4-1-flash-1214/) | DeepSeek | Sparse MoE (causal encoder-decoder) | 552B backbone + 196B Engram; 8B active prefill, 16B active decode (2.9% of backbone) |
| 143 | 2026-12-17 | [Mistral 5 Flash Preview (422B-A24B)](./143_2026-12-17_mistral-5-flash-preview-422b-a24b/) | Mistral AI | Hybrid MoE | 422.1B total, 24.1B active (5.7% active) |
| 144 | 2026-12-17 | [Mistral 5 Nano Preview (95B-A7B)](./144_2026-12-17_mistral-5-nano-preview-95b-a7b/) | Mistral AI | Hybrid MoE | 95.2B total, 6.7B active (7.0% active) |
| 145 | 2026-12-18 | [INTELLECT-4 (284B)](./145_2026-12-18_intellect-4/) | Prime Intellect | Sparse MoE | 284B total, 13B active (4.6% active) |
| 146 | 2026-12-18 | [Muse Glimmer 1.5 (30B)](./146_2026-12-18_muse-glimmer-1-5-30b/) | Meta | Dense | 29.6B parameters (including perception encoder) |
| 147 | 2026-12-18 | [Nemotron Cascade 3 (30B-A3B)](./147_2026-12-18_nemotron-cascade-3-30b-a3b/) | NVIDIA | Hybrid MoE | 30B total, 3B active (10% active) |
| 148 | 2026-12-22 | [Dory2.0 (4B)](./148_2026-12-22_dory2-0-4b/) | NVIDIA | Dense hybrid | 4B parameters |
| 149 | 2026-12-22 | [Sage-NCP-Preview (9B)](./149_2026-12-22_sage-ncp-preview-9b/) | Shanghai AI Laboratory | Dense hybrid | 8.9B total |
| 150 | 2026-12-23 | [GLM-5.4 (744B)](./150_2026-12-23_glm-5-4/) | Z.ai | Sparse MoE | 744B total, 40B active (5.4% active), 754B with the MTP layer |
| 151 | 2026-12-24 | [Tencent Hy4.1-flash (220B-A12B)](./151_2026-12-24_tencent-hy4-1-flash-220b-a12b/) | Tencent | Sparse MoE | 220B total (155.5B backbone, 63.5B Engram, plus vision encoder and drafter), 11.3B active per text token (5.1% of total, 7.3% of backbone) |
| 152 | 2026-12-25 | [Ling 3.3 Flash (560B)](./152_2026-12-25_ling-3-3-flash/) | InclusionAI | Sparse hybrid | 560B total, 25B active (4.5% active) |

Regenerate with `python3 scripts/build.py <output-dir>` after re-downloading the pages (see `scripts/`).
