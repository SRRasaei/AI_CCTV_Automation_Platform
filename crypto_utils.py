# crypto_utils.py
"""
رمزگذاری/رمزگشایی رمز عبور دوربین‌ها با Fernet.

نکته‌ی امنیتی مهم (اصلاح‌شده):
  نسخه‌ی قبلی این فایل، در صورت نبود ~/.ai_cctv_key، کلید Fernet را با
  PBKDF2 از یک رشته‌ی ثابت و عمومی در کد منبع (b"change_this_default_password")
  + یک salt ثابت می‌ساخت. یعنی این کلید برای *همه‌ی* نصب‌های این برنامه
  در دنیا یکسان بود — هر کسی که این سورس را داشت می‌توانست همان کلید را
  بسازد و password_enc هرکسی را رمزگشایی کند. این یعنی «رمزگذاری» عملاً
  امنیت واقعی در برابر کسی که فایل را می‌بیند فراهم نمی‌کرد.

  اصلاح: حالا برای نصب‌های جدید، کلید با Fernet.generate_key() یعنی واقعاً
  تصادفی (CSPRNG) ساخته می‌شود و فقط روی همان دستگاه ذخیره می‌شود.
  سازگاری با قبل: اگر ~/.ai_cctv_key از قبل وجود داشته باشد (نصب‌های قبلی)،
  همان فایل بدون تغییر خوانده می‌شود — رمزهای قبلاً ذخیره‌شده همچنان قابل
  رمزگشایی هستند و نیازی به migration نیست.
"""
import os
import stat
from cryptography.fernet import Fernet

KEY_FILE = os.path.expanduser("~/.ai_cctv_key")


def _get_or_create_key() -> bytes:
    if os.path.exists(KEY_FILE):
        try:
            with open(KEY_FILE, "rb") as f:
                key = f.read().strip()
            Fernet(key)
            return key
        except Exception:
            raise RuntimeError("کلید رمزنگاری نامعتبر است؛ از restore امن کلید یا تغییر رمزها استفاده کنید")

    # نصب جدید — کلید کاملاً تصادفی و یکتا برای این دستگاه بساز
    key = Fernet.generate_key()
    os.makedirs(os.path.dirname(KEY_FILE), exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(KEY_FILE, flags, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(fd, "wb") as f:
            f.write(key)
    except FileExistsError:
        with open(KEY_FILE, "rb") as f:
            key = f.read().strip()
        Fernet(key)
    return key


def encrypt_password(password: str) -> str:
    if not password:
        return ""
    key = _get_or_create_key()
    f = Fernet(key)
    return f.encrypt(password.encode()).decode()


def decrypt_password(encrypted: str) -> str:
    if not encrypted:
        return ""
    key = _get_or_create_key()
    f = Fernet(key)
    return f.decrypt(encrypted.encode()).decode()

# Explicit names make the same protection clear for all secret types.
encrypt_secret = encrypt_password
decrypt_secret = decrypt_password