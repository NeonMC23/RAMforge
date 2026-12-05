# Model Intelligence

## Artifact identity

`ModelIntelligence.artifact` contains:

- `fingerprint`: `fnv1a64:<hash>:size=<bytes>`;
- `method`: explicitly "GGUF header sample + exact file size
  (FNV-1a, non-cryptographic)";
- exact file bytes, architecture, quantization;
- `complete`: fingerprint and architecture present.

The fingerprint reads a bounded 64 KiB header and includes the file size. It is
cheap and stable enough to separate local artifacts, but it is not a
cryptographic content hash. A file with the same header and size but different
later bytes would collide in principle. This is documented rather than hidden.

A missing fingerprint prevents exact reuse. The model can still be inspected and
structurally estimated.

## Structural summary

`StructureSummary` exposes:

- dense / MoE / unknown;
- layers, hidden size, heads, KV heads, context maximum;
- vocabulary size;
- expert count and experts used per token;
- tensor count and parameter count;
- the model profile's quantization mix and unsupported tensor formats.

Values come from GGUF metadata. Missing fields are listed in
`unknown_fields`; they are not inferred.

## Task classification

Task classification is separate from architecture kind.

Recognised tasks:

`text-generation`, `embedding`, `reranking`, `speech-recognition`,
`text-to-speech`, `ocr`, `image-generation`, `image-understanding`,
`video-understanding`, `multimodal-generation`, `other`, `unknown`.

Modalities: text, audio, image, video, 3D, unknown.

Evidence used:

- architecture name (whisper, idol, clip/llava/qwen2vl/mllama, bert/nomic/jina,
  bark/parler/xtts, llama/qwen/deepseek/gptneox/lfm3, ...);
- metadata prefixes (`stt.`, `idol.`, `clip.`, `vision.`, `tts.`);
- pooling metadata for embeddings;
- tokenizer and block-count structural evidence for a decoder;
- names/descriptions only as secondary reranker hints.

A model can have multiple tasks and modalities. Ambiguity remains `unknown`
rather than being forced into text generation.

## Real classifications

| Model | Architecture | Tasks | Modalities | Execution registry |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct Q4_0 | qwen2 | text-generation | text | supported |
| Qwen2.5-7B-Instruct Q4_K_M | qwen2 | text-generation | text | supported |
| SmolLM2-135M-Instruct Q4_K_M | llama | text-generation | text | supported |
| Whisper Large v3 Q4_K_M | whisper | speech-recognition | audio | unsupported by current runtime |
| Idol Q8_0 | idol | image-generation | image, 3D | unsupported by current runtime |
| phonon-40m-en | unknown | unknown | unknown | not supported / unknown |

Whisper metadata includes `stt.*` frontend and capability fields; Idol metadata
includes `idol.*` decoder fields. The classifier uses those, not just the
filename.

## Support versus task

`ModelExecutionSupport` answers whether the current forgeCORE execution registry
can run the architecture. Task classification answers what the model does. These
are independent:

- Whisper is correctly classified as speech recognition but unsupported by the
  current runtime;
- Idol is correctly classified as image generation but unsupported;
- phonon remains unknown and therefore abstains.

## Limitations

- `GgufModel` does not expose shard count, so `ArtifactIdentity.shard_count` is
  currently `1` even for a merged multi-shard model.
- Tensor-level multimodal component analysis is limited to metadata keys and
  tensor names available in `GgufModel`.
- Task classification is heuristic; a genuinely new architecture may remain
  unknown until a rule is added.
- No tokenizer content hash is stored separately; it is part of the artifact
  fingerprint and model profile.
- No OCR/TTS/image model was executable in the current runtime, so those task
  classes are architectural only.
