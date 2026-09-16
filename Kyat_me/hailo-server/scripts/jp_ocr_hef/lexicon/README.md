Thermal v3 lexicon (PII-free)

Public toponyms + common / katakana nouns only. No real waybills, personal
names, street-level addresses, phones, or tracking numbers.

Files:
  ppocrv5_dict.txt     vendored PaddleOCR PP-OCRv5 dict (18383 lines, U+3000 first)
  public_toponyms.txt  prefectures / wards / major stations
  common_nouns.txt     generic facility nouns
  katakana_nouns.txt   generic katakana nouns
  nakaguro_style.txt   ラ・セゾン-style middle-dot names (not personal PII)
  chiyoda_smoke.txt    public Chiyoda toponyms for v2 regression smoke

ppocrv5_dict.txt is Apache-2.0 from PaddlePaddle/PaddleOCR
(ppocr/utils/dict/ppocrv5_dict.txt). Load with charset.parse_dict_line;
never str.strip() (that drops U+3000).
