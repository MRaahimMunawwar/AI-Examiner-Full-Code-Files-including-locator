SYNTHETIC TEST DATA - DO NOT USE FOR GRADING.

`out/transcriptions_Anonymous 02_1.csv` was seeded by hand to prove that
`FYP\code\transcribe_crops.py` writes the exact CSV format that
`FYP\code\end_to_end_exam_pipeline.py --transcriptions` accepts. Every `transcription`
value is the literal string "SEEDED"; no OCR model was run and no handwriting was read.

The run it fed (`../e2e_ocrformat/Anon02_ocrformat.result.json`, score 0.0/24.0) proves
the plumbing, not the reading. Real transcriptions come from `qwen_ocr_kaggle.ipynb`.
