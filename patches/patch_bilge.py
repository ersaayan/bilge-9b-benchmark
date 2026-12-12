"""llama.cpp'ye Bilge-9B pre-tokenizer desteği ekler (GGUF dönüşümü ve doğru tokenization için).

Kullanım:  python patch_bilge.py /yol/llama.cpp
Test edilen llama.cpp commit'i: e43fe3ba5c48839c749b328a44ea35cd85ce93df (2026-12-11)
Aynı değişikliğin diff hâli: llama-cpp-bilge-pretokenizer.patch
"""
import sys
L = (sys.argv[1] if len(sys.argv) > 1 else "/content/llama.cpp").rstrip("/") + "/"
h = open(L+"src/llama-vocab.h").read()
if "PRE_TYPE_BILGE" not in h:
    import re
    last = re.findall(r"LLAMA_VOCAB_PRE_TYPE_\w+\s*=\s*(\d+),", h)
    n = max(map(int, last)) + 1
    # enum'un son elemanından sonra ekle
    idx = h.rfind(f"= {n-1},")
    eol = h.find("\n", idx)
    h = h[:eol+1] + f"    LLAMA_VOCAB_PRE_TYPE_BILGE             = {n},\n" + h[eol+1:]
    open(L+"src/llama-vocab.h","w").write(h)
c = open(L+"src/llama-vocab.cpp").read()
if "PRE_TYPE_BILGE" not in c:
    rx = r'"[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",'
    c = c.replace("            case LLAMA_VOCAB_PRE_TYPE_LLAMA3:\n",
        "            case LLAMA_VOCAB_PRE_TYPE_BILGE:\n"
        "                // BILGEM Bilge: llama3 regex, Ingilizce kisaltma kurallari yok (Turkce kesme isareti ekleri)\n"
        "                regex_exprs = {\n                    " + rx + "\n                };\n                break;\n"
        "            case LLAMA_VOCAB_PRE_TYPE_LLAMA3:\n", 1)
    anchor = '            } else if (\n                    tokenizer_pre == "llama3"   ||'
    assert anchor in c, "llama-vocab.cpp anchor bulunamadi"
    c = c.replace(anchor, '            } else if (tokenizer_pre == "bilge") {\n                pre_type = LLAMA_VOCAB_PRE_TYPE_BILGE;\n                clean_spaces = false;\n' + anchor, 1)
    open(L+"src/llama-vocab.cpp","w").write(c)
b = open(L+"conversion/base.py").read()
if '"bilge"' not in b:
    anchor = "        if chkhsh == "
    i = b.find(anchor)
    b = b[:i] + '        if chkhsh == "01afdd8ef5978ceb978175f65f846c9773537eeb4ae45ab9c5242bd8bf2224a6":\n            # ref: https://huggingface.co/BILGEM-AI/Bilge-9B-base\n            res = "bilge"\n' + b[i:]
    open(L+"conversion/base.py","w").write(b)
print("yama uygulandi")
