"""Windows user-scoped credential protection for the local operator."""

import base64
import ctypes
from ctypes import wintypes
import os

PREFIX = "dpapi:"


class DataBlob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]


def _transform(data, protect):
    if os.name != "nt":
        raise OSError("Windows credential protection is unavailable")
    buffer = ctypes.create_string_buffer(data)
    source = DataBlob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    result = DataBlob()
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    function = crypt.CryptProtectData if protect else crypt.CryptUnprotectData
    function.argtypes = [ctypes.POINTER(DataBlob), ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DataBlob)]
    function.restype = wintypes.BOOL
    if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        kernel.LocalFree.argtypes = [ctypes.c_void_p]
        kernel.LocalFree.restype = ctypes.c_void_p
        kernel.LocalFree(result.data)


def protect(value):
    if not value or value.startswith(PREFIX):
        return value
    return PREFIX + base64.b64encode(_transform(value.encode("utf-8"), True)).decode("ascii")


def unprotect(value):
    if not value or not value.startswith(PREFIX):
        return value
    return _transform(base64.b64decode(value[len(PREFIX):], validate=True), False).decode("utf-8")
