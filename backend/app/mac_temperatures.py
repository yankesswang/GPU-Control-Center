"""Short-lived IOHID probe. Keep private macOS APIs isolated from the worker."""
import ctypes as c
import json
import re


def summarize(readings):
    # Several dies share a product name. Keep the hottest reading per bank,
    # without guessing which sensor corresponds to a CPU or GPU core.
    result = {}
    for name, value in readings:
        match = re.fullmatch(r'(PMU2? tdie)\d+', name)
        bank = match[1] if match else 'NAND' if re.fullmatch(r'NAND CH\d+ temp', name) else None
        if bank and 0 < value < 150:
            result[bank] = max(result.get(bank, 0), round(value, 1))
    return result


def readings():
    io = c.CDLL('/System/Library/Frameworks/IOKit.framework/IOKit')
    cf = c.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')
    ptr = c.c_void_p

    def bind(name, result, *args):
        fn = getattr(io if name.startswith('IO') else cf, name)
        fn.argtypes, fn.restype = args, result
        return fn

    client = bind('IOHIDEventSystemClientCreate', ptr, ptr)(None)
    if not client:
        return
    # Apple vendor-defined page 0xff00, temperature usage 5.
    xml = (b'<plist version="1.0"><dict><key>PrimaryUsagePage</key><integer>65280</integer>'
           b'<key>PrimaryUsage</key><integer>5</integer></dict></plist>')
    data = bind('CFDataCreate', ptr, ptr, c.c_char_p, c.c_long)(None, xml, len(xml))
    filters = bind('CFPropertyListCreateWithData', ptr, ptr, ptr, c.c_int, ptr, ptr)(None, data, 0, None, None)
    if not filters:
        return
    bind('IOHIDEventSystemClientSetMatching', c.c_int, ptr, ptr)(client, filters)
    services = bind('IOHIDEventSystemClientCopyServices', ptr, ptr)(client)
    if not services:
        return
    utf8 = 0x08000100
    key = bind('CFStringCreateWithCString', ptr, ptr, c.c_char_p, c.c_int)(None, b'Product', utf8)
    item = bind('CFArrayGetValueAtIndex', ptr, ptr, c.c_long)
    event = bind('IOHIDServiceClientCopyEvent', ptr, ptr, c.c_int, ptr, c.c_int)
    prop = bind('IOHIDServiceClientCopyProperty', ptr, ptr, ptr)
    string = bind('CFStringGetCString', c.c_bool, ptr, ptr, c.c_long, c.c_int)
    value = bind('IOHIDEventGetFloatValue', c.c_double, ptr, c.c_int)
    for index in range(bind('CFArrayGetCount', c.c_long, ptr)(services)):
        service = item(services, index)
        sample = event(service, 15, None, 0)
        name = prop(service, key)
        buf = c.create_string_buffer(256)
        if sample and name and string(name, buf, len(buf), utf8):
            yield buf.value.decode(), value(sample, 15 << 16)


if __name__ == '__main__':
    print(json.dumps(summarize(readings())))
