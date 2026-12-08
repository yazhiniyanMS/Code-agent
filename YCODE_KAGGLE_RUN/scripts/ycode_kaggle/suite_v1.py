"""YCode Kaggle suite v1: 49 executable problems in the seven categories of the run specification (A-G).

Written for this run, independently of the training generators. Every item has a reference solution that passes
its own tests (checked by tests/test_suite.py), and tests/test_suite.py checks that no item's name or code
skeleton is produced by the training generators. Items are tested by running the candidate with the tests
appended, like the repository's own sets (`ycode.lm.evaluate.run_tests`).

Categories: A basic generation, B intermediate programming, C debugging, D instruction following,
E reasoning, F code quality / robustness, G generalization (reworded, renamed or reformatted variants).
The suite is a *report* set: it is never used to choose a checkpoint or a configuration.
"""

from __future__ import annotations

from dataclasses import dataclass

SUITE_VERSION = "ycode-kaggle-suite-v1"
BUGFIX_PROMPT = "This function has a bug. Find and fix it:\n```python\n{code}\n```"
CATEGORIES = {"A": "basic code generation", "B": "intermediate programming", "C": "debugging",
              "D": "instruction following", "E": "reasoning", "F": "code quality and robustness",
              "G": "generalization"}
SRC = "# ---candidate-source-ends---\n"  # tests may read the candidate's own source above this marker


@dataclass(frozen=True)
class Item:
    cat: str
    name: str
    prompt: str
    tests: str
    reference: str


def _w(task: str) -> str:
    return f"Write a Python function {task}"


def _read_src() -> str:
    """Test prelude: `_src` becomes the candidate's own source (everything above the marker comment)."""
    return (SRC + "import sys as _s\n_src = open(_s.argv[0]).read().split('# ---candidate-source' + '-ends---')[0]\n")


ITEMS: tuple[Item, ...] = (
    # ------------------------------------------------------------------ A: basic generation
    Item("A", "area_rectangle", _w("`area_rectangle(w, h)` that returns the area of a rectangle with width w and height h."),
         "assert area_rectangle(3, 4) == 12\nassert area_rectangle(0, 5) == 0\nassert area_rectangle(2.5, 2) == 5.0\n"
         "assert area_rectangle(1, 1) == 1",
         "def area_rectangle(w, h):\n    return w * h\n"),
    Item("A", "initials", _w("`initials(name)` that returns the upper-case first letters of the words in name, e.g. 'grace brewster hopper' gives 'GBH'."),
         "assert initials('grace brewster hopper') == 'GBH'\nassert initials('ada lovelace') == 'AL'\n"
         "assert initials('x') == 'X'\nassert initials('') == ''",
         "def initials(name):\n    return ''.join(w[0].upper() for w in name.split())\n"),
    Item("A", "last_char", _w("`last_char(s)` that returns the last character of the string s, or an empty string if s is empty."),
         "assert last_char('hello') == 'o'\nassert last_char('') == ''\nassert last_char('a') == 'a'\nassert last_char('ab ') == ' '",
         "def last_char(s):\n    return s[-1] if s else ''\n"),
    Item("A", "count_words", _w("`count_words(s)` that returns how many whitespace-separated words the string s contains."),
         "assert count_words('the quick brown fox') == 4\nassert count_words('') == 0\nassert count_words('  a   b ') == 2\n"
         "assert count_words('one') == 1",
         "def count_words(s):\n    return len(s.split())\n"),
    Item("A", "sum_of_squares", _w("`sum_of_squares(nums)` that returns the sum of the squares of the numbers in the list nums."),
         "assert sum_of_squares([1, 2, 3]) == 14\nassert sum_of_squares([]) == 0\nassert sum_of_squares([-2, 2]) == 8\n"
         "assert sum_of_squares([0.5]) == 0.25",
         "def sum_of_squares(nums):\n    return sum(x * x for x in nums)\n"),
    Item("A", "repeat_joined", _w("`repeat_joined(s, n)` that returns s repeated n times, separated by a dash, e.g. repeat_joined('ab', 3) is 'ab-ab-ab'. For n = 0 return an empty string."),
         "assert repeat_joined('ab', 3) == 'ab-ab-ab'\nassert repeat_joined('x', 1) == 'x'\nassert repeat_joined('x', 0) == ''\n"
         "assert repeat_joined('', 2) == '-'",
         "def repeat_joined(s, n):\n    return '-'.join([s] * n)\n"),
    Item("A", "is_leap_year", _w("`is_leap_year(y)` that returns True if the year y is a leap year in the Gregorian calendar, otherwise False."),
         "assert is_leap_year(2024)\nassert not is_leap_year(2023)\nassert not is_leap_year(1900)\nassert is_leap_year(2000)",
         "def is_leap_year(y):\n    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)\n"),
    # ------------------------------------------------------------ B: intermediate programming
    Item("B", "find_index", _w("`find_index(sorted_items, target)` that uses binary search on the ascending list sorted_items and returns the index of target, or -1 if it is absent."),
         "assert find_index([1, 3, 5, 7, 9], 7) == 3\nassert find_index([1, 3, 5, 7, 9], 4) == -1\nassert find_index([], 1) == -1\n"
         "assert find_index([2], 2) == 0\nassert find_index(list(range(0, 1000, 2)), 998) == 499",
         "def find_index(sorted_items, target):\n    lo, hi = 0, len(sorted_items) - 1\n    while lo <= hi:\n"
         "        mid = (lo + hi) // 2\n        if sorted_items[mid] == target:\n            return mid\n"
         "        if sorted_items[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n"),
    Item("B", "fib_list", _w("`fib_list(n)` that returns a list with the first n Fibonacci numbers, starting 0, 1, 1, 2. For n = 0 return an empty list."),
         "assert fib_list(0) == []\nassert fib_list(1) == [0]\nassert fib_list(2) == [0, 1]\nassert fib_list(7) == [0, 1, 1, 2, 3, 5, 8]",
         "def fib_list(n):\n    out = []\n    a, b = 0, 1\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n"),
    Item("B", "merge_sorted", _w("`merge_sorted(a, b)` that merges two ascending lists into one ascending list without using sort or sorted."),
         "assert merge_sorted([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]\nassert merge_sorted([], [1]) == [1]\n"
         "assert merge_sorted([1, 1], [1]) == [1, 1, 1]\nassert merge_sorted([5], [1, 2]) == [1, 2, 5]",
         "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n"
         "        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n"
         "            out.append(b[j])\n            j += 1\n    return out + a[i:] + b[j:]\n"),
    Item("B", "Counter2", "Write a Python class `Counter2` with a method `add(item)` that counts items, a method `count(item)` that returns how often item was added (0 if never), and a method `most_common()` that returns the item with the highest count (None if nothing was added).",
         "c = Counter2()\nassert c.most_common() is None\nc.add('a')\nc.add('b')\nc.add('a')\nassert c.count('a') == 2\n"
         "assert c.count('z') == 0\nassert c.most_common() == 'a'",
         "class Counter2:\n    def __init__(self):\n        self.counts = {}\n\n    def add(self, item):\n"
         "        self.counts[item] = self.counts.get(item, 0) + 1\n\n    def count(self, item):\n"
         "        return self.counts.get(item, 0)\n\n    def most_common(self):\n"
         "        if not self.counts:\n            return None\n        return max(self.counts, key=self.counts.get)\n"),
    Item("B", "group_by_length", _w("`group_by_length(words)` that returns a dict mapping each word length to the list of words with that length, in their original order."),
         "assert group_by_length(['a', 'bb', 'c', 'dd']) == {1: ['a', 'c'], 2: ['bb', 'dd']}\nassert group_by_length([]) == {}\n"
         "assert group_by_length(['xyz']) == {3: ['xyz']}\nassert group_by_length(['b', 'a']) == {1: ['b', 'a']}",
         "def group_by_length(words):\n    out = {}\n    for w in words:\n        out.setdefault(len(w), []).append(w)\n    return out\n"),
    Item("B", "gcd_list", _w("`gcd_list(nums)` that returns the greatest common divisor of all the positive integers in the list nums (for an empty list return 0)."),
         "assert gcd_list([12, 18, 24]) == 6\nassert gcd_list([7]) == 7\nassert gcd_list([]) == 0\nassert gcd_list([8, 9]) == 1",
         "def gcd_list(nums):\n    g = 0\n    for n in nums:\n        a, b = g, n\n        while b:\n            a, b = b, a % b\n        g = a\n    return g\n"),
    Item("B", "rotate_left", _w("`rotate_left(items, k)` that returns a new list with the items rotated k positions to the left; k may be larger than the list length."),
         "assert rotate_left([1, 2, 3, 4], 1) == [2, 3, 4, 1]\nassert rotate_left([1, 2, 3], 4) == [2, 3, 1]\n"
         "assert rotate_left([], 3) == []\nassert rotate_left([1, 2], 0) == [1, 2]",
         "def rotate_left(items, k):\n    if not items:\n        return []\n    k %= len(items)\n    return items[k:] + items[:k]\n"),
    # ------------------------------------------------------------------------ C: debugging
    Item("C", "range_total", BUGFIX_PROMPT.format(code='def range_total(n):\n    """Return the sum of the integers from 1 to n inclusive."""\n    total = 0\n    for i in range(1, n):\n        total += i\n    return total'),
         "assert range_total(4) == 10\nassert range_total(1) == 1\nassert range_total(0) == 0\nassert range_total(10) == 55",
         "def range_total(n):\n    total = 0\n    for i in range(1, n + 1):\n        total += i\n    return total\n"),
    Item("C", "average_of", BUGFIX_PROMPT.format(code='def average_of(nums):\n    """Return the arithmetic mean of a non-empty list of numbers."""\n    return sum(nums) // len(nums)'),
         "assert average_of([1, 2]) == 1.5\nassert average_of([4]) == 4\nassert average_of([1, 2, 3, 4]) == 2.5\nassert average_of([0, 10]) == 5",
         "def average_of(nums):\n    return sum(nums) / len(nums)\n"),
    Item("C", "append_item", BUGFIX_PROMPT.format(code='def append_item(item, items=[]):\n    """Return a new list holding the items followed by item; the default must start empty on every call."""\n    items.append(item)\n    return items'),
         "assert append_item(1) == [1]\nassert append_item(2) == [2]\nassert append_item(3, [1, 2]) == [1, 2, 3]\n"
         "lst = [9]\nappend_item(1, lst)\nassert lst == [9]",
         "def append_item(item, items=None):\n    items = [] if items is None else list(items)\n    items.append(item)\n    return items\n"),
    Item("C", "longest_word", BUGFIX_PROMPT.format(code='def longest_word(words):\n    """Return the longest word in the list; for ties return the first one."""\n    best = words[0]\n    for w in words:\n        if len(w) >= len(best):\n            best = w\n    return best'),
         "assert longest_word(['aa', 'bb', 'c']) == 'aa'\nassert longest_word(['a', 'bbb', 'ccc']) == 'bbb'\nassert longest_word(['x']) == 'x'\n"
         "assert longest_word(['ab', 'abc', 'abd']) == 'abc'",
         "def longest_word(words):\n    best = words[0]\n    for w in words:\n        if len(w) > len(best):\n            best = w\n    return best\n"),
    Item("C", "count_evens", BUGFIX_PROMPT.format(code='def count_evens(nums):\n    """Return how many of the numbers are even."""\n    count = 0\n    for n in nums:\n        if n % 2 == 0:\n            count = 1\n    return count'),
         "assert count_evens([2, 4, 6]) == 3\nassert count_evens([1, 3]) == 0\nassert count_evens([]) == 0\nassert count_evens([1, 2, 3, 4]) == 2",
         "def count_evens(nums):\n    count = 0\n    for n in nums:\n        if n % 2 == 0:\n            count += 1\n    return count\n"),
    Item("C", "has_duplicates", BUGFIX_PROMPT.format(code='def has_duplicates(items):\n    """Return True if any value occurs more than once in items."""\n    seen = set()\n    for x in items:\n        if x in seen:\n            return False\n        seen.add(x)\n    return True'),
         "assert has_duplicates([1, 2, 1])\nassert not has_duplicates([1, 2, 3])\nassert not has_duplicates([])\nassert has_duplicates(['a', 'a'])",
         "def has_duplicates(items):\n    seen = set()\n    for x in items:\n        if x in seen:\n            return True\n        seen.add(x)\n    return False\n"),
    Item("C", "swap_pair", BUGFIX_PROMPT.format(code='def swap_pair(pair):\n    """Return a tuple with the two elements of pair swapped."""\n    a, b = pair\n    a = b\n    b = a\n    return (a, b)'),
         "assert swap_pair((1, 2)) == (2, 1)\nassert swap_pair(('x', 'y')) == ('y', 'x')\nassert swap_pair((3, 3)) == (3, 3)\nassert swap_pair([5, 6]) == (6, 5)",
         "def swap_pair(pair):\n    a, b = pair\n    return (b, a)\n"),
    # ------------------------------------------------------------- D: instruction following
    Item("D", "smallest_two", _w("`smallest_two(nums)` that returns a tuple (smallest, second_smallest) of the list nums, which has at least two items. Do not use sort or sorted."),
         _read_src() + "assert 'sort' not in _src\n" +
         "assert smallest_two([5, 2, 9, 1]) == (1, 2)\nassert smallest_two([3, 3]) == (3, 3)\nassert smallest_two([-1, -5, 0]) == (-5, -1)\n"
         "assert isinstance(smallest_two([1, 2]), tuple)",
         "def smallest_two(nums):\n    a = b = float('inf')\n    for n in nums:\n        if n < a:\n            a, b = n, a\n        elif n < b:\n            b = n\n    return (a, b)\n"),
    Item("D", "greeting", _w("`greeting(name, *, punctuation='!')` that returns the string 'Hello, ' followed by name and then the punctuation. The punctuation must be a keyword-only argument. Return the string, do not print it."),
         "assert greeting('Ada') == 'Hello, Ada!'\nassert greeting('Bo', punctuation='?') == 'Hello, Bo?'\n"
         "try:\n    greeting('Bo', '?')\n    raise SystemExit('punctuation must be keyword-only')\nexcept TypeError:\n    pass",
         "def greeting(name, *, punctuation='!'):\n    return 'Hello, ' + name + punctuation\n"),
    Item("D", "clamp_documented", _w("`clamp_documented(x, low, high)` that returns x limited to the range from low to high. The function must have a docstring."),
         "assert clamp_documented(5, 0, 3) == 3\nassert clamp_documented(-1, 0, 3) == 0\nassert clamp_documented(2, 0, 3) == 2\n"
         "assert clamp_documented.__doc__ and clamp_documented.__doc__.strip()",
         "def clamp_documented(x, low, high):\n    \"\"\"Return x limited to the range from low to high.\"\"\"\n    return max(low, min(x, high))\n"),
    Item("D", "format_price", _w("`format_price(cents)` that takes an integer number of cents and returns a string in the exact format '$12.05' (a dollar sign, the dollars, a dot and two digits for the cents). Return only the string."),
         "assert format_price(1205) == '$12.05'\nassert format_price(5) == '$0.05'\nassert format_price(100) == '$1.00'\nassert format_price(0) == '$0.00'",
         "def format_price(cents):\n    return f'${cents // 100}.{cents % 100:02d}'\n"),
    Item("D", "even_squares", _w("`even_squares(nums)` that returns a list with the squares of the even numbers of nums, in order. Use a single list comprehension and no explicit for statement."),
         _read_src() + "import ast as _a\nassert not any(isinstance(n, _a.For) for n in _a.walk(_a.parse(_src)))\n" +
         "assert even_squares([1, 2, 3, 4]) == [4, 16]\nassert even_squares([]) == []\nassert even_squares([1, 3]) == []\nassert even_squares([-2]) == [4]",
         "def even_squares(nums):\n    return [n * n for n in nums if n % 2 == 0]\n"),
    Item("D", "first_and_last", _w("`first_and_last(items)` that returns a list holding only the first and the last element of items. For an empty list return an empty list. Do not print anything."),
         "import io, contextlib\n_buf = io.StringIO()\nwith contextlib.redirect_stdout(_buf):\n    r1 = first_and_last([1, 2, 3])\n    r2 = first_and_last([])\n"
         "assert r1 == [1, 3]\nassert r2 == []\nassert first_and_last([7]) == [7, 7]\nassert _buf.getvalue() == ''",
         "def first_and_last(items):\n    if not items:\n        return []\n    return [items[0], items[-1]]\n"),
    Item("D", "to_title_pairs", _w("`to_title_pairs(d)` that takes a dict of string keys to numbers and returns a list of strings 'Key=value' where Key is the key with its first letter capitalized, sorted alphabetically by key, e.g. {'b': 2, 'a': 1} gives ['A=1', 'B=2']."),
         "assert to_title_pairs({'b': 2, 'a': 1}) == ['A=1', 'B=2']\nassert to_title_pairs({}) == []\nassert to_title_pairs({'x': 0}) == ['X=0']\n"
         "assert to_title_pairs({'cat': 3, 'ant': 1}) == ['Ant=1', 'Cat=3']",
         "def to_title_pairs(d):\n    return [f'{k.capitalize()}={d[k]}' for k in sorted(d)]\n"),
    # ----------------------------------------------------------------------- E: reasoning
    Item("E", "second_largest_distinct", _w("`second_largest_distinct(nums)` that returns the second largest distinct value in nums, or None if there are fewer than two distinct values."),
         "assert second_largest_distinct([3, 1, 2]) == 2\nassert second_largest_distinct([5, 5, 4]) == 4\nassert second_largest_distinct([2, 2]) is None\n"
         "assert second_largest_distinct([]) is None\nassert second_largest_distinct([-1, -2, -3]) == -2",
         "def second_largest_distinct(nums):\n    vals = sorted(set(nums), reverse=True)\n    return vals[1] if len(vals) > 1 else None\n"),
    Item("E", "longest_run", _w("`longest_run(s)` that returns the length of the longest block of identical consecutive characters in the string s (0 for the empty string)."),
         "assert longest_run('aabbbc') == 3\nassert longest_run('') == 0\nassert longest_run('abc') == 1\nassert longest_run('xxxxy') == 4\n"
         "assert longest_run('abbbbaaa') == 4",
         "def longest_run(s):\n    best = cur = 0\n    prev = None\n    for ch in s:\n        cur = cur + 1 if ch == prev else 1\n        prev = ch\n        best = max(best, cur)\n    return best\n"),
    Item("E", "balanced", _w("`balanced(s)` that returns True if the round, square and curly brackets in the string s are balanced and correctly nested, otherwise False. Other characters are ignored."),
         "assert balanced('([]{})')\nassert not balanced('([)]')\nassert balanced('')\nassert not balanced('((')\nassert balanced('a(b)c')\nassert not balanced('}{')",
         "def balanced(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n"
         "        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n"),
    Item("E", "running_max", _w("`running_max(nums)` that returns a list where element i is the largest of nums[0..i]."),
         "assert running_max([1, 3, 2, 5, 4]) == [1, 3, 3, 5, 5]\nassert running_max([]) == []\nassert running_max([2]) == [2]\nassert running_max([5, 1]) == [5, 5]",
         "def running_max(nums):\n    out = []\n    for n in nums:\n        out.append(n if not out or n > out[-1] else out[-1])\n    return out\n"),
    Item("E", "min_coins", _w("`min_coins(coins, amount)` that returns the smallest number of coins from the list coins (each may be used any number of times) that add up to amount, or -1 if that is impossible."),
         "assert min_coins([1, 2, 5], 11) == 3\nassert min_coins([2], 3) == -1\nassert min_coins([1], 0) == 0\nassert min_coins([3, 7], 10) == 2\n"
         "assert min_coins([1, 3, 4], 6) == 2",
         "def min_coins(coins, amount):\n    INF = float('inf')\n    dp = [0] + [INF] * amount\n    for a in range(1, amount + 1):\n"
         "        for c in coins:\n            if c <= a and dp[a - c] + 1 < dp[a]:\n                dp[a] = dp[a - c] + 1\n    return -1 if dp[amount] == INF else dp[amount]\n"),
    Item("E", "count_pairs", _w("`count_pairs(nums, k)` that returns how many pairs of positions i < j satisfy nums[i] + nums[j] == k."),
         "assert count_pairs([1, 2, 3, 4], 5) == 2\nassert count_pairs([1, 1, 1], 2) == 3\nassert count_pairs([], 1) == 0\nassert count_pairs([5], 10) == 0\n"
         "assert count_pairs([2, 2, 3], 4) == 1",
         "def count_pairs(nums, k):\n    n = 0\n    for i in range(len(nums)):\n        for j in range(i + 1, len(nums)):\n            if nums[i] + nums[j] == k:\n                n += 1\n    return n\n"),
    Item("E", "transpose", _w("`transpose(matrix)` that returns the transpose of a non-empty rectangular matrix given as a list of rows."),
         "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\nassert transpose([[1]]) == [[1]]\nassert transpose([[1, 2]]) == [[1], [2]]\n"
         "assert transpose([[1], [2], [3]]) == [[1, 2, 3]]",
         "def transpose(matrix):\n    return [list(row) for row in zip(*matrix)]\n"),
    # ------------------------------------------------------------ F: code quality / robustness
    Item("F", "safe_divide", _w("`safe_divide(a, b)` that returns a divided by b, or None when b is zero."),
         "assert safe_divide(6, 3) == 2\nassert safe_divide(1, 0) is None\nassert safe_divide(0, 5) == 0\nassert safe_divide(-4, 2) == -2\nassert safe_divide(1, 4) == 0.25",
         "def safe_divide(a, b):\n    if b == 0:\n        return None\n    return a / b\n"),
    Item("F", "parse_int", _w("`parse_int(s)` that converts the string s to an int and returns None if s is not a valid integer (after stripping whitespace)."),
         "assert parse_int('42') == 42\nassert parse_int(' -7 ') == -7\nassert parse_int('abc') is None\nassert parse_int('') is None\nassert parse_int('3.5') is None",
         "def parse_int(s):\n    try:\n        return int(s.strip())\n    except ValueError:\n        return None\n"),
    Item("F", "mean_value", _w("`mean_value(nums)` that returns the arithmetic mean of nums and raises ValueError when nums is empty."),
         "assert mean_value([1, 2, 3]) == 2\nassert mean_value([5]) == 5\ntry:\n    mean_value([])\n    raise SystemExit('expected ValueError')\nexcept ValueError:\n    pass\n"
         "assert mean_value([0.5, 1.5]) == 1.0",
         "def mean_value(nums):\n    if not nums:\n        raise ValueError('empty')\n    return sum(nums) / len(nums)\n"),
    Item("F", "get_nested", _w("`get_nested(d, keys, default=None)` that follows the list of keys through nested dicts and returns the value found, or default if any key is missing or a non-dict is reached."),
         "d = {'a': {'b': {'c': 1}}, 'x': 5}\nassert get_nested(d, ['a', 'b', 'c']) == 1\nassert get_nested(d, ['a', 'z'], 'no') == 'no'\n"
         "assert get_nested(d, ['x', 'y']) is None\nassert get_nested(d, []) == d\nassert get_nested({}, ['a'], 0) == 0",
         "def get_nested(d, keys, default=None):\n    cur = d\n    for k in keys:\n        if not isinstance(cur, dict) or k not in cur:\n            return default\n        cur = cur[k]\n    return cur\n"),
    Item("F", "chunk", _w("`chunk(items, size)` that splits the list items into consecutive lists of length size (the last may be shorter) and raises ValueError if size is less than 1."),
         "assert chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\nassert chunk([], 3) == []\nassert chunk([1, 2], 5) == [[1, 2]]\n"
         "for bad in (0, -1):\n    try:\n        chunk([1], bad)\n        raise SystemExit('expected ValueError')\n    except ValueError:\n        pass",
         "def chunk(items, size):\n    if size < 1:\n        raise ValueError('size must be positive')\n    return [items[i:i + size] for i in range(0, len(items), size)]\n"),
    Item("F", "normalize_spaces", _w("`normalize_spaces(s)` that strips the string s and replaces every run of whitespace inside it by a single space."),
         "assert normalize_spaces('  a   b  ') == 'a b'\nassert normalize_spaces('a\\tb\\nc') == 'a b c'\nassert normalize_spaces('') == ''\nassert normalize_spaces('x') == 'x'",
         "def normalize_spaces(s):\n    return ' '.join(s.split())\n"),
    Item("F", "unique_ordered", _w("`unique_ordered(items)` that returns the items without duplicates, keeping the first occurrence of each and the original order. The items may include unhashable values such as lists."),
         "assert unique_ordered([3, 1, 3, 2, 1]) == [3, 1, 2]\nassert unique_ordered([]) == []\nassert unique_ordered([[1], [1], [2]]) == [[1], [2]]\n"
         "assert unique_ordered(['a', 'a']) == ['a']",
         "def unique_ordered(items):\n    out = []\n    for x in items:\n        if x not in out:\n            out.append(x)\n    return out\n"),
    # ------------------------------------------------------------------- G: generalization
    Item("G", "sum_csv", _w("`sum_csv(text)` that takes a string of integers separated by commas, such as '4,5,6', and returns their sum; an empty string gives 0."),
         "assert sum_csv('4,5,6') == 15\nassert sum_csv('') == 0\nassert sum_csv('10') == 10\nassert sum_csv('-1,1') == 0",
         "def sum_csv(text):\n    return sum(int(p) for p in text.split(',')) if text else 0\n"),
    Item("G", "words_over", _w("`words_over(sentence, n)` that returns the list of words in sentence that have more than n letters, in order."),
         "assert words_over('the quick brown fox', 3) == ['quick', 'brown']\nassert words_over('', 1) == []\nassert words_over('a bb ccc', 2) == ['ccc']\n"
         "assert words_over('aa bb', 5) == []",
         "def words_over(sentence, n):\n    return [w for w in sentence.split() if len(w) > n]\n"),
    Item("G", "span", "Given a list xs of numbers, define `span(xs)` returning the difference between its largest and smallest value. An empty list gives 0.",
         "assert span([3, 9, 1]) == 8\nassert span([]) == 0\nassert span([4]) == 0\nassert span([-5, 5]) == 10",
         "def span(xs):\n    return max(xs) - min(xs) if xs else 0\n"),
    Item("G", "pick_odd_positions", _w("`pick_odd_positions(seq)` that returns the elements of seq at the positions 1, 3, 5, ... (counting from zero), as a list."),
         "assert pick_odd_positions([10, 20, 30, 40, 50]) == [20, 40]\nassert pick_odd_positions([]) == []\nassert pick_odd_positions([1]) == []\n"
         "assert pick_odd_positions('abcd') == ['b', 'd']",
         "def pick_odd_positions(seq):\n    return [seq[i] for i in range(1, len(seq), 2)]\n"),
    Item("G", "celsius_table", _w("`celsius_table(temps)` that takes a list of Fahrenheit temperatures and returns a list of the Celsius values rounded to one decimal, using (f - 32) * 5 / 9."),
         "assert celsius_table([32, 212]) == [0.0, 100.0]\nassert celsius_table([]) == []\nassert celsius_table([98.6]) == [37.0]\nassert celsius_table([-40]) == [-40.0]",
         "def celsius_table(temps):\n    return [round((f - 32) * 5 / 9, 1) for f in temps]\n"),
    Item("G", "tally_letters", _w("`tally_letters(text)` that returns a dict with the number of times each lower-case letter a-z appears in text, ignoring case, spaces and other characters."),
         "assert tally_letters('Aab!') == {'a': 2, 'b': 1}\nassert tally_letters('') == {}\nassert tally_letters('1 2') == {}\nassert tally_letters('ZzZ') == {'z': 3}",
         "def tally_letters(text):\n    out = {}\n    for ch in text.lower():\n        if 'a' <= ch <= 'z':\n            out[ch] = out.get(ch, 0) + 1\n    return out\n"),
    Item("G", "mirror_check", "Implement `mirror_check(token)`: it must be True when token (a string) is the same read from the right as from the left, ignoring letter case, and False otherwise.",
         "assert mirror_check('Level')\nassert not mirror_check('abc')\nassert mirror_check('')\nassert mirror_check('Aa')\nassert not mirror_check('ab')",
         "def mirror_check(token):\n    t = token.lower()\n    return t == t[::-1]\n"),
)


def items(cats: str | None = None) -> list[Item]:
    return [i for i in ITEMS if not cats or i.cat in cats]


def category_counts() -> dict[str, int]:
    out: dict[str, int] = {}
    for i in ITEMS:
        out[i.cat] = out.get(i.cat, 0) + 1
    return out


def manifest() -> dict:
    import hashlib
    import json

    rows = [[i.cat, i.name, i.prompt, i.tests] for i in ITEMS]
    return {"suite": SUITE_VERSION, "items": len(ITEMS), "per_category": category_counts(),
            "fingerprint": hashlib.sha256(json.dumps(rows).encode()).hexdigest()}
