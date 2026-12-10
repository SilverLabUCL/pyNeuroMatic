# -*- coding: utf-8 -*-
"""
[Module description].

Part of pyNeuroMatic, a Python implementation of NeuroMatic for analyzing,
acquiring and simulating electrophysiology data.

If you use this software in your research, please cite:
Rothman JS and Silver RA (2018) NeuroMatic: An Integrated Open-Source 
Software Toolkit for Acquisition, Analysis and Simulation of 
Electrophysiological Data. Front. Neuroinform. 12:14. 
doi: 10.3389/fninf.2018.00014

Copyright (c) 2026 The Silver Lab, University College London.
Licensed under MIT License - see LICENSE file for details.

Original NeuroMatic: https://github.com/SilverLabUCL/NeuroMatic
Website: https://github.com/SilverLabUCL/pyNeuroMatic
Paper: https://doi.org/10.3389/fninf.2018.00014
"""
from __future__ import annotations

import fnmatch
import inspect
import math
from typing import Callable

from colorama import Fore

import pyneuromatic.core.nm_history as nmh

CHANNEL_CHARS: tuple = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K",
                "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V",
                "W", "X", "Y", "Z")

CONFIRM_YNC: tuple = ("y", "yes", "n", "no", "c", "cancel")  # see prompt_yes_no()

# for testing
BADTYPES: tuple = (None, 3, 3.14, True, [], (), {}, set(), "string", Fore)
BADNAMES: tuple = ("", "all", "none", "self", "nan", "string", "inf", "-inf", "b&dn@me!")


def badtypes(
        ok: list = []  # list of items that are ok (not bad)
) -> list:
    badlist: list = [None, 3, 3.14, True, [], (), {}, set(), "string", Callable]
    for o in ok:
        badlist.remove(o)
    return badlist


def number_ok(
    number: object | list[object],
    must_be_integer: bool = False,
    inf_is_ok: bool = False,
    nan_is_ok: bool = False,
    zero_is_ok: bool = True,
    neg_is_ok: bool = True,
    pos_is_ok: bool = True,
    complex_is_ok: bool = False,
) -> bool:
    """
    Check if object(s) is a number.

    :param number: object or list of objects to check.
    :type number: object or list
    :param must_be_integer: object must be an integer.
    :type must_be_integer: bool, optional
    :param inf_is_ok: infinity is ok.
    :type inf_is_ok: bool, optional
    :param nan_is_ok: NaN is ok.
    :type nan_is_ok: bool, optional
    :param zero_is_ok: 0 is ok.
    :type zero_is_ok: bool, optional
    :param neg_is_ok: negative number is ok.
    :type neg_is_ok: bool, optional
    :param pos_is_ok: positive number is ok.
    :type pos_is_ok: bool, optional
    :param complex_is_ok: complex number is ok.
    :type complex_is_ok: bool, optional
    :return: True if number is ok, otherwise False.
    :rtype: bool
    """
    if number is None:
        return False
    if not isinstance(number, list):
        number = [number]  # convert to list of numbers
    if len(number) == 0:  # no number
        return False
    for n in number:
        if must_be_integer and not isinstance(n, int):
            return False
        if isinstance(n, bool):
            return False
        if isinstance(n, complex):
            if complex_is_ok:
                continue
            else:
                return False
        if not isinstance(n, int) and not isinstance(n, float):
            return False
        if math.isinf(n):
            if inf_is_ok:
                continue
            else:
                return False
        if math.isnan(n):
            if nan_is_ok:
                continue
            else:
                return False
        if not zero_is_ok and n == 0:
            return False
        if not neg_is_ok and n < 0:
            return False
        if not pos_is_ok and n > 0:
            return False
    return True


def name_ok(
    name: str,
    ok_names: str | list[str] = [],
    ok_strings: str | list[str] = ["_"],
) -> bool:
    """Check if name is alpha-numeric.

    :param name: name to check.
    :type name: str
    :param ok_names: list of names that are ok.
    :type ok_names: str or List[str]
    :param ok_strings: list of strings/symbols that are ok to include in name.
    :type ok_strings: str or List[str]
    :return: True if name ok, otherwise False.
    :rtype: bool
    """
    if not isinstance(name, str):
        return False
    if len(name) > 0 and not name[0].isalpha():  # first char must be alpha
        return False

    if isinstance(ok_names, str):
        ok_names = [ok_names]
    elif not isinstance(ok_names, list):
        e = type_error_str(ok_names, "ok_names", "string or list")
        raise TypeError(e)
    for ok_name in ok_names:
        if not isinstance(ok_name, str):
            e = type_error_str(ok_name, "ok_names: list item", "string")
            raise TypeError(e)
        if name.lower() == ok_name.lower():
            return True

    if isinstance(ok_strings, str):
        ok_strings = [ok_strings]
    elif not isinstance(ok_strings, list):
        e = type_error_str(ok_strings, "ok_strings", "string or list")
        raise TypeError(e)
    for ok_str in ok_strings:
        if not isinstance(ok_str, str):
            e = type_error_str(ok_strings, "ok_strings: list item", "string")
            raise TypeError(e)
        name = name.replace(ok_str, "")  # remove ok strings from name

    if not name.isalnum():
        return False

    return name.lower() not in BADNAMES  # compare lower-case name


def name_next_seq(
    names: list[str],  # existing names, e.g. ['RecordA0', 'RecordA1'...]
    prefix: str,  # prefix of names, e.g. 'A'
    first: int = 0,  # first number of sequence
) -> int:  # e.g. 3
    """Find next sequence number of a list of names.
    Names are case insensitive.

    :param names: list of names (keys) with format PREFIX + SEQ#.
    :type names: List[str]
    :param prefix: True for single quotes, False for double quotes.
    :type prefix: str
    :param first: first number of sequence.
    :type first: int
    :return: next unused sequence number.
    :rtype: int
    """
    if not isinstance(names, list):
        e = type_error_str(names, "names", "List[string]")
        raise TypeError(e)
    if not isinstance(prefix, str):
        e = type_error_str(prefix, "prefix", "string")
        raise TypeError(e)
    if not prefix or not name_ok(prefix):
        raise ValueError("prefix: %s" % prefix)
    if not isinstance(first, int):
        e = type_error_str(first, "first", "integer")
        raise TypeError(e)
    if first < 0:
        raise ValueError("first: %s" % first)

    imax = -1
    for name in names:
        if not isinstance(name, str):
            e = type_error_str(name, "name", "string")
            raise TypeError(e)
        name = name.lower()
        istr = name.replace(prefix.lower(), "")
        if str.isdigit(istr):
            imax = max(imax, int(istr))
    if imax >= first:
        return imax + 1
    return first


def keys_are_equal(
    keys1: str | list[str],
    keys2: str | list[str],
    case_sensitive: bool = False,
) -> bool:
    """Determine if two lists contain the same keys.
    Comparison can be either case sensitive or insensitive (default).
    Order does not matter.

    :param keys1: first key list.
    :type keys1: List[str]
    :param keys2: second key list.
    :type prefix: List[str]
    :param keys2: second key list.
    :type prefix: List[str]
    :return: True if key lists are the same, otherwise False.
    :rtype: bool
    """
    if not hasattr(keys1, "__iter__"):
        return False
    if not hasattr(keys2, "__iter__"):
        return False
    if not isinstance(keys1, list):
        keys1 = list(keys1)
    if not isinstance(keys2, list):
        keys2 = list(keys2)
    if len(keys1) != len(keys2):
        return False
    for k1 in keys1:
        if not isinstance(k1, str):
            return False
        found = False
        for k2 in keys2:
            if not isinstance(k2, str):
                return False
            if case_sensitive:
                if k1 == k2:
                    found = True
                    break
            else:
                if k1.lower() == k2.lower():
                    found = True
                    break
        if not found:
            return False
    return True


def remove_special_char(
    text: str | list[str], 
    ok_char: list[str] = [], 
    bad_char: list[str] = []
) -> str | list[str]:
    """Remove non-alpha-numeric characters from text.

    :param text: text.
    :type text: str or list
    :param ok_char: list of ok characters, e.g. ['_', '.'].
    :type ok_char: list, optional
    :param bad_char: list of bad characters, e.g. ['3', 'n'].
    :type bad_char: list, optional
    :return: text without alpha-numeric characters.
    :rtype: str or list
    """
    if not text:
        return ""
    if isinstance(text, str):
        ostr = ""
        for c in text:
            if c in bad_char:
                continue
            if c in ok_char or c.isalnum():
                ostr += c
        return ostr
    if isinstance(text, list):
        olist = []
        for t in text:
            ostr = ""
            if isinstance(t, str):
                for c in t:
                    if c in bad_char:
                        continue
                    if c in ok_char or c.isalnum():
                        ostr += c
            olist.append(ostr)
        return olist
    return ""


def int_list_to_seq_str(
    int_list: list[int], 
    seperator: str = ", ", 
    seperator_at_end: bool = False
) -> str:
    """Convert list of integers to a sequence string.

    :param int_list: list of integers, e.g. [0,1,5,6,7,12,19,20,21,22].
    :type int_list: list
    :param seperator: sequence seperator string, e.g. ', ' or ';'.
    :type seperator: str, optional
    :param seperator_at_end: include seperator at end of sequence.
    :type seperator_at_end: bool, optional
    :return: sequence string, e.g. '0, 1, 5-7, 12, 19-22'.
    :rtype: str
    """
    if not isinstance(seperator, str):
        seperator = ", "
    if not isinstance(int_list, list):
        if isinstance(int_list, int):
            return str(int_list)
        else:
            return ""
    if len(int_list) == 1:
        i = int_list[0]
        if isinstance(i, int):
            return str(i)
        else:
            return ""
    ilist = []
    for i in int_list:
        if isinstance(i, int):
            ilist.append(i)
    imin = min(ilist)
    imax = max(ilist)
    seq_started = False
    sfirst = ilist[0]
    slist = []
    for i in range(imin, imax + 1):  # [0,1,2,3,4,5,6,7,8]
        if i in ilist:
            if seq_started:
                if i == imax:  # last integer
                    if sfirst + 1 == i:
                        slist.append(str(sfirst))
                        slist.append(str(i))
                    else:
                        slist.append(str(sfirst) + "-" + str(i))
            else:
                if i == imax:  # last integer
                    slist.append(str(i))
                else:
                    sfirst = i
                    seq_started = True
        elif seq_started:
            slast = i - 1
            if sfirst == slast:
                slist.append(str(sfirst))
            elif sfirst + 1 == slast:
                slist.append(str(sfirst))
                slist.append(str(slast))
            else:
                slist.append(str(sfirst) + "-" + str(slast))
            seq_started = False
    seqstr = seperator.join(slist)
    if seperator_at_end:
        return seqstr + seperator
    return seqstr


def channel_char(
    chan_num: int | list[int], 
    char_list: tuple[str] = CHANNEL_CHARS
) -> str | list[str]:
    """Convert channel number(s) to character.

    :param chan_num: channel number, e.g. 0.
    :type chan_num: int or list
    :param char_list: list of channel characters, e.g. ['A', 'B', 'C', 'D'].
    :type char_list: list, optional
    :return: channel character, e.g. 'A'. UNKNOWN: ''.
    :rtype: str or list
    """
    if not isinstance(char_list, list):
        char_list = CHANNEL_CHARS  # use default NM list
    if isinstance(chan_num, int):
        if chan_num >= 0 and chan_num < len(char_list):
            cc = char_list[chan_num]
            return cc.upper()
        else:
            return ""
    if isinstance(chan_num, list):
        clist = []
        for i in chan_num:
            if i >= 0 and i < len(char_list):
                cc = char_list[i]
                clist.append(cc.upper())
            else:
                clist.append("")
        return clist
    return ""


def channel_num(
    chan_char: str | list[str], 
    char_list: tuple[str] = CHANNEL_CHARS
) -> int | list[int]:
    """Convert channel character(s) to number.

    :param chan_char: channel character, e.g. 'A', or list of characters.
    :type chan_char: str or list
    :param char_list: list of channel characters, e.g. ['A', 'B', 'C', 'D'].
    :type char_list: list, optional
    :return: channel number(s), e.g. 0. UNKNOWN: -1.
    :rtype: int or list
    """
    if not isinstance(char_list, list):
        char_list = CHANNEL_CHARS
    if isinstance(chan_char, str):
        for i, c in enumerate(char_list):
            if chan_char.upper() == c.upper():
                return i
        return -1
    if isinstance(chan_char, list):
        ilist = []
        for c1 in chan_char:
            if isinstance(c1, str) and len(c1) == 1:
                i1 = -1
                for i2, c2 in enumerate(char_list):
                    if c1.upper() == c2.upper():
                        i1 = i2
                        break
                ilist.append(i1)
            else:
                ilist.append(-1)
        return ilist
    return -1


def channel_char_check(
    chan_char: str | list[str], 
    char_list: tuple[str] = CHANNEL_CHARS
) -> str | list[str]:
    """Check channel character

    :param chan_char: channel character, e.g. 'A', or list of characters.
    :type chan_char: str or list
    :param char_list: list of channel characters, e.g. ['A', 'B', 'C', 'D'].
    :type char_list: list, optional
    :return: the channel character if ok. UNKNOWN: ''.
    :rtype: str or list
    """
    if isinstance(chan_char, str):
        cnum = channel_num(chan_char, char_list=char_list)
        if isinstance(cnum, int) and cnum >= 0:
            return chan_char.upper()  # enforce upper case
    if isinstance(chan_char, list):
        clist = []
        for c in chan_char:
            cnum = channel_num(c, char_list=char_list)
            if isinstance(cnum, int) and cnum >= 0:
                clist.append(c)
            else:
                clist.append("")
        return clist
    return ""


def channel_char_search(
    text: str, 
    chan_char: str
) -> int:
    """Search for channel character in text (backwards search).

    :param text: text to search, e.g. 'RecordA127'.
    :type text: str
    :param chan_char: channel character to find, e.g. 'A'.
    :type chan_char: str
    :return: string location of channel character. NOT FOUND: -1.
    :rtype: int
    :raises TypeError: if chan_char is not alphabetical.
    """
    if not text or not isinstance(text, str):
        return -1
    if not chan_char or not isinstance(chan_char, str):
        return -1
    if not chan_char.isalpha():
        e = "bad chan_char: " + "channel character is not alphabetical"
        raise TypeError(e)
    irange = reversed(range(len(text)))  # search backwards for first alpha
    ifound = -1
    for i in irange:
        if text[i].isalpha():
            ifound = i
            break
    i1 = ifound - len(chan_char) + 1
    i2 = i1 + len(chan_char)
    if text[i1:i2].upper() == chan_char.upper():
        return i1
    return -1


def parse_data_name(
    name: str,
    char_list: tuple[str] = CHANNEL_CHARS
) -> tuple[str, str, int] | None:
    """Parse a data name into prefix, channel, and epoch.

    Parses from the end of the string to detect the NeuroMatic naming pattern:
    {prefix}{channel}{epoch} where channel is a single uppercase letter and
    epoch is a sequence of digits.

    Args:
        name: Data name like "RecordA0", "avgB12", "WaveC100".
        char_list: Valid channel characters (default: A-Z).

    Returns:
        Tuple of (prefix, channel_char, epoch_num) if pattern found,
        or None if name doesn't match the pattern.

    Examples:
        >>> parse_data_name("RecordA0")
        ('Record', 'A', 0)
        >>> parse_data_name("avgB12")
        ('avg', 'B', 12)
        >>> parse_data_name("nopattern")
        None
    """
    if not name or not isinstance(name, str):
        return None

    # Find trailing digits (epoch) - parse from end
    i = len(name) - 1
    while i >= 0 and name[i].isdigit():
        i -= 1

    # Must have at least one trailing digit
    if i == len(name) - 1:
        return None

    epoch_str = name[i + 1:]
    epoch_num = int(epoch_str)

    # Check for channel character (single uppercase letter from char_list)
    if i < 0:
        return None

    potential_channel = name[i].upper()
    if potential_channel not in char_list:
        return None

    channel_char = potential_channel
    prefix = name[:i]

    # Prefix cannot be empty
    if not prefix:
        return None

    return (prefix, channel_char, epoch_num)


def match_prefix(pattern: str, prefix: str) -> bool:
    """Return True if *pattern* matches *prefix* (case-insensitive).

    If *pattern* contains ``*``, ``?``, or ``[``, uses :mod:`fnmatch`
    wildcard matching against the full prefix.  Otherwise falls back to
    a case-insensitive ``startswith`` check so that partial prefixes
    (e.g. ``"Rec"`` matching ``"Record"``) continue to work as before.

    Args:
        pattern: User-supplied prefix or wildcard pattern.
        prefix:  Detected prefix from :func:`parse_data_name`.

    Returns:
        True if the pattern matches the prefix.
    """
    if any(c in pattern for c in ('*', '?', '[')):
        return fnmatch.fnmatch(prefix.lower(), pattern.lower())
    return prefix.lower().startswith(pattern.lower())


def format_epoch_string(data_names: list[str]) -> str:
    """Format a list of array names as a compact epoch string for notes.

    Extracts epoch numbers via ``parse_data_name``, sorts them, then chooses
    the most compact representation:

    1. **Consecutive** (step = 1, n ≥ 2): ``"0-9"``
    2. **Arithmetic series** (constant step > 1, n ≥ 3): ``"1-13:3"``
    3. **Grouped ranges** (multiple consecutive runs): ``"[0-4,10-14]"``
    4. **Everything else**: ``"[0,2,5]"``

    Args:
        data_names: List of NMData array names (e.g. ``["RecordA0", "RecordA2"]``).

    Returns:
        Compact epoch string.

    Examples:
        >>> format_epoch_string(["RecordA0", "RecordA1", "RecordA2"])
        '0-2'
        >>> format_epoch_string(["RecordA1", "RecordA4", "RecordA7", "RecordA10"])
        '1-10:3'
        >>> format_epoch_string(["RecordA0", "RecordA1", "RecordA10", "RecordA11"])
        '[0-1,10-11]'
        >>> format_epoch_string(["RecordA0", "RecordA2", "RecordA5"])
        '[0,2,5]'
    """
    epoch_nums = []
    for dname in data_names:
        parsed = parse_data_name(dname)
        epoch_nums.append(str(parsed[2]) if parsed is not None else dname)
    try:
        ints = sorted(int(e) for e in epoch_nums)
    except ValueError:
        return "[" + ",".join(epoch_nums) + "]"

    if not ints:
        return "[]"

    lo, hi = ints[0], ints[-1]

    if len(ints) == 1:
        return "[%d]" % lo

    # Case 1: all consecutive (step = 1)
    if ints == list(range(lo, hi + 1)):
        return "%d-%d" % (lo, hi)

    # Case 2: arithmetic series with constant step > 1 (requires n >= 3)
    if len(ints) >= 3:
        step = ints[1] - ints[0]
        if step > 1 and all(ints[i] - ints[i - 1] == step for i in range(1, len(ints))):
            return "%d-%d:%d" % (lo, hi, step)

    # Case 3: group into maximal consecutive runs, format each as "lo" or "lo-hi"
    groups: list[list[int]] = [[ints[0]]]
    for x in ints[1:]:
        if x == groups[-1][-1] + 1:
            groups[-1].append(x)
        else:
            groups.append([x])
    parts = ["%d-%d" % (g[0], g[-1]) if len(g) > 2 else ",".join(str(x) for x in g) for g in groups]
    return "[" + ",".join(parts) + "]"


def type_error_str(
    obj: object,
    obj_name: str,
    type_str: str
) -> str:
    """Create error message for TypeError.

    :param obj: the object with invalid type.
    :type obj: object
    :param obj_name: name of the parameter/variable.
    :type obj_name: str
    :param type_str: expected type string.
    :type type_str: str
    :return: error message string.
    :rtype: str
    """
    return f"{obj_name}: expected {type_str} but got {type(obj).__name__} {obj}"


def value_error_str(
    obj: object, 
    obj_name: str, 
    constraint_str: str = ""
) -> str:
    """Create error message for ValueError.

    :param obj: the object with invalid value.
    :type obj: object
    :param obj_name: name of the parameter/variable.
    :type obj_name: str
    :param constraint_str: optional description of valid values or constraint.
    :type constraint_str: str
    :return: error message string.
    :rtype: str
    """
    if constraint_str:
        return f"{obj_name}: expected {constraint_str} but got {obj}"
    else:
        return f"{obj_name}: {obj}"


def prompt_yes_no(
    prompt: str,
    title: str = "",
    path: str | None = None,
    frame: int = 1,
    cancel: bool = True,
    answer: str | None = None,  # for testing, bypasses input()
) -> str:
    """Get user yes/no/cancel input

    :param prompt: prompt message.
    :type prompt: str
    :param title: prompt title.
    :type title: str
    :param path: function path.
    :type path: str
    :param frame: inspect frame # for creating path.
    :type frame: int
    :param cancel: include 'cancel' option.
    :type cancel: bool
    :param answer: answer that will bypass input, for testing purposes.
    :type answer: str
    :return: user input, 'y', 'n', 'c' or 'error'
    :rtype: str
    """
    ok = list(CONFIRM_YNC)
    if not isinstance(prompt, str):
        prompt = ""
    if cancel:
        txt = prompt + "\n" + "(y)es (n)o (c)ancel: "
    else:
        txt = prompt + "\n" + "(y)es, (n)o: "
        ok.remove("c")
        ok.remove("cancel")
    if path is None:
        path = nmh.get_path(inspect.stack(), frame=frame)
    if not isinstance(path, str):
        path = ""
    # else:
        # path = path  # + '.userinput'
    if path:
        txt = path + ":\n" + txt
    if title:
        txt = title + ":\n" + txt
    if prompt.lower() == "testprompt":
        return txt
    if not isinstance(answer, str):
        answer = input(txt)
    a = answer.lower()
    if a in ok:
        return a[:1]  # 'y', 'n' or 'c'
    return "error"


def kwargs_repr(
    func: Callable,
    values: dict,
    text: dict[str, str] | None = None,
    always: tuple[str, ...] = (),
) -> str:
    """Keyword arguments as written in a command, e.g. ", n_epochs=4,
    fill=1.0", leaving out those equal to *func*'s defaults (#441), except
    those in *always* (so a script doesn't change if a default does).

    :param func: the function called (its signature gives the defaults).
    :param values: argument name → value, in the order written.
    :param text: argument name → text written instead of repr(value), e.g.
        a function's name.
    :param always: argument names written even when equal to the default.
    """
    params = inspect.signature(func).parameters
    text = text or {}
    written = []
    for name, value in values.items():
        param = params.get(name)
        if name not in always and param is not None \
                and param.default is not inspect.Parameter.empty:
            default = param.default
            try:
                same = (isinstance(value, bool) == isinstance(default, bool)
                        and not callable(value) and bool(value == default))
            except Exception:  # e.g. an array
                same = False
            if same:
                continue
        written.append("%s=%s" % (name, text.get(name, repr(value))))
    return "".join(", " + w for w in written)


def number_repr(value):
    """*value* as Python for a command: repr, except NaN, inf and -inf as
    ``float('nan')``, ``float('inf')``, ``float('-inf')`` (repr's ``nan``
    and ``inf`` aren't names Python knows); in a list or dict too (#577)."""
    if isinstance(value, list):
        return "[%s]" % ", ".join(number_repr(v) for v in value)
    if isinstance(value, dict):
        return "{%s}" % ", ".join("%r: %s" % (k, number_repr(v)) for k, v in value.items())
    if isinstance(value, float) and not math.isfinite(value):
        return "float('%s')" % ("nan" if math.isnan(value) else "-inf" if value < 0 else "inf")
    return repr(value)


def names_repr(names: list[str]) -> str:
    """*names* as Python for a command: the list, or (when shorter) numbered
    names written as ranges, so a long list stays short and still runs::

        names_repr(["E0", "E1", "E2"])           # "['E0', 'E1', 'E2']"
        names_repr([f"E{i}" for i in range(1000)])
        # "[f'E{i}' for i in range(1000)]"
        names_repr([f"E{i}" for i in range(10)] + ["E15"])
        # "[f'E{i}' for i in range(10)] + ['E15']"

    Names must share a prefix and end in a number to be written as ranges;
    a run of 3 or more evenly spaced numbers becomes a range.
    """
    import re

    plain = repr(list(names))
    parsed = [re.fullmatch(r"(.*?)(\d+)", name) if isinstance(name, str) else None
              for name in names]
    if len(names) < 3 or not all(parsed) or "{" in parsed[0].group(1) \
            or len({m.group(1) for m in parsed}) != 1 \
            or any(m.group(2) != str(int(m.group(2))) for m in parsed):  # e.g. "E01"
        return plain
    prefix = parsed[0].group(1)
    numbers = [int(m.group(2)) for m in parsed]

    parts: list[str] = []
    singles: list[str] = []
    i = 0
    while i < len(numbers):
        step = numbers[i + 1] - numbers[i] if i + 1 < len(numbers) else 0
        j = i + 1
        while step > 0 and j < len(numbers) and numbers[j] - numbers[j - 1] == step:
            j += 1
        if step > 0 and j - i >= 3:  # a run: a range
            if singles:
                parts.append(repr(singles))
                singles = []
            first, stop = numbers[i], numbers[j - 1] + 1
            args = (str(stop) if first == 0 and step == 1
                    else "%d, %d" % (first, stop) if step == 1
                    else "%d, %d, %d" % (first, stop, step))
            parts.append("[f%r for i in range(%s)]" % (prefix + "{i}", args))
            i = j
        else:
            singles.append(names[i])
            i += 1
    if singles:
        parts.append(repr(singles))
    compact = " + ".join(parts)
    return compact if len(compact) < len(plain) else plain


def combine_scope_names(
    all_names: list[str],
    set_names: list[str] | None,
    group_names: list[str] | None,
    operator: str | None,
) -> list[str]:
    """Names from *all_names* allowed by a set and/or group selection.

    ``None`` means that tier is not selected. When both are selected,
    *operator* (``"AND"`` or ``"OR"``) combines them.
    """
    if set_names is not None and group_names is not None:
        if operator not in ("AND", "OR"):
            raise RuntimeError("Choose AND or OR to combine the selected Epoch Set and Group")
        allowed = (
            set(set_names).intersection(group_names)
            if operator == "AND"
            else set(set_names).union(group_names)
        )
    elif set_names is not None:
        allowed = set(set_names)
    elif group_names is not None:
        allowed = set(group_names)
    else:
        return all_names
    return [name for name in all_names if name in allowed]
