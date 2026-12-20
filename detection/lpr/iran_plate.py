# detection/lpr/iran_plate.py
import re
from dataclasses import dataclass

# ─── حروف تک‌کاراکتری پلاک ───────────────────────────────────────────────────
_SINGLE_LETTERS = {
    'ب', 'پ', 'ت', 'ج', 'چ', 'ح', 'خ', 'د', 'ر', 'ز', 'ژ',
    'س', 'ص', 'ط', 'ع', 'ف', 'ق', 'ک', 'گ', 'ل', 'م', 'ن',
    'و', 'ه', 'ی',
}
# الف چند‌کاراکتری است — نمی‌تواند در character class قرار بگیرد
PLATE_LETTERS = _SINGLE_LETTERS | {'الف'}

_DIGIT_FIX = {
    'O':'0','o':'0','D':'0','Q':'0',
    'I':'1','l':'1','|':'1',
    'Z':'2','z':'2','B':'8','S':'5','G':'6',
    '٠':'0','١':'1','٢':'2','٣':'3','٤':'4',
    '٥':'5','٦':'6','٧':'7','٨':'8','٩':'9',
    '۰':'0','۱':'1','۲':'2','۳':'3','۴':'4',
    '۵':'5','۶':'6','۷':'7','۸':'8','۹':'9',
}

_LETTER_FIX = {'ك':'ک','ي':'ی','ة':'ه','آ':'الف','ا':'الف'}

_VALID_PROVINCE_CODES = set(f"{i:02d}" for i in range(100))

# ─── regex صحیح برای پلاک ایران با named groups ──────────────────────────────
# "الف" چندکاراکتری است — باید با alternation مدیریت شود نه character class
# ترتیب: "الف" اول (طولانی‌تر) تا greedy match درست عمل کند
_LETTERS_ALT = 'الف|' + '|'.join(sorted(_SINGLE_LETTERS))

_PLATE_RE = re.compile(
    r'(?P<left>\d{2})\s*(?P<letter>' + _LETTERS_ALT + r')\s*(?P<right>\d{3})\s*(?:ایران)?\s*(?P<prov>\d{2})',
    re.UNICODE,
)
_PLATE_RE_NO_PROVINCE = re.compile(
    r'(?P<left>\d{2})\s*(?P<letter>' + _LETTERS_ALT + r')\s*(?P<right>\d{3})',
    re.UNICODE,
)


@dataclass
class IranPlate:
    left_digits:   str  = ""
    letter:        str  = ""
    right_digits:  str  = ""
    province_code: str  = ""
    raw:           str  = ""
    valid:         bool = False
    plate_type:    str  = "personal"

    @property
    def formatted(self) -> str:
        if not self.valid:
            return self.raw
        return f"{self.left_digits}{self.letter}{self.right_digits} ایران {self.province_code}"

    @property
    def compact(self) -> str:
        if not self.valid:
            return self.raw
        return f"{self.left_digits}{self.letter}{self.right_digits}-{self.province_code}"


def normalize_text(text: str) -> str:
    """
    تبدیل کاراکترهای اشتباه OCR به فرمت استاندارد.
    مهم: جایگزینی‌های حرفی (مثل ا→الف) بعد از جایگزینی‌های عددی انجام می‌شوند
    تا کلماتی مثل «ایران» که حاوی «ا» هستند خراب نشوند.
    """
    # ۱. جایگزینی اعداد (character by character — امن است)
    result = []
    for ch in text:
        result.append(_DIGIT_FIX.get(ch, ch))
    text = ''.join(result)

    # ۲. جایگزینی حروف — فقط موردی که کلمه مستقل هستند
    # «ا» تنها (احاطه‌شده با فاصله یا عدد) → «الف»
    # از word boundary یا lookaround استفاده می‌کنیم
    import re as _re
    # «ا» که بین دو عدد نشسته یا در ابتدا/انتهای کلمه است → الف
    text = _re.sub(r'(?<!\w)ا(?!\w)', 'الف', text)
    text = text.replace('ك', 'ک')
    text = text.replace('ي', 'ی')
    text = text.replace('ة', 'ه')
    return text


def parse_plate(raw_text: str) -> IranPlate:
    text  = normalize_text(raw_text.strip())
    plate = IranPlate(raw=raw_text)

    m = _PLATE_RE.search(text)
    if m:
        plate.left_digits   = m.group("left")
        plate.letter        = m.group("letter")
        plate.right_digits  = m.group("right")
        plate.province_code = m.group("prov")
        plate.valid = (
            len(plate.left_digits)  == 2 and
            len(plate.right_digits) == 3 and
            plate.letter in PLATE_LETTERS and
            plate.province_code in _VALID_PROVINCE_CODES
        )
        return plate

    m2 = _PLATE_RE_NO_PROVINCE.search(text)
    if m2:
        plate.left_digits  = m2.group("left")
        plate.letter       = m2.group("letter")
        plate.right_digits = m2.group("right")
        plate.valid = (
            plate.letter in PLATE_LETTERS and
            len(plate.right_digits) == 3
        )
    return plate


def plates_match(p1: str, p2: str) -> bool:
    n1 = normalize_text(p1.replace(" ", "").replace("ایران", ""))
    n2 = normalize_text(p2.replace(" ", "").replace("ایران", ""))
    return n1 == n2
