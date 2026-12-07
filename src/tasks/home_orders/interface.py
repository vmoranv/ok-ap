"""Read the homestead board, material popups and workshop queues from the game UI."""

import re
import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np

from src.data.feature_list import FeatureList
from src.data.page import page_home_order
from src.image.ocr_text import simplified


class OrderReadError(RuntimeError):
    """A game view could not be verified well enough to change the order or queue."""


def clean(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def item_name(text):
    # The OCR can alternate between simplified and traditional glyphs for the same label.
    return simplified(clean(text))


def ratio(text):
    match = re.fullmatch(r"([\d,.]+[KkMm万萬]?)\/(\d+)", clean(text))
    if match and int(match[2]) > 0:
        return match[1], int(match[2])
    return None


def crop(frame, left, top, right, bottom):
    h, w = frame.shape[:2]
    return frame[round(top * h) : round(bottom * h), round(left * w) : round(right * w)]


def _level(frame, x, y):
    return np.median(crop(frame, x - 0.002, y - 0.002, x + 0.002, y + 0.002))


def badge_tier(frame, x, y):
    # The blue, purple and orange badge backgrounds are shared by the game locales.
    field = crop(frame, x - 0.014, y - 0.009, x + 0.014, y + 0.009)
    hue, saturation, value = cv2.split(cv2.cvtColor(field, cv2.COLOR_BGR2HSV))
    for tier, low, high, minimum_saturation in (
        ("normal", 106, 116, 65),
        ("intermediate", 124, 134, 55),
        ("advanced", 13, 22, 135),
    ):
        mask = (hue >= low) & (hue <= high) & (saturation >= minimum_saturation) & (value > 110)
        if mask.mean() > 0.31:
            return tier
    return None


def is_detail(frame):
    return (
        _level(frame, 0.300, 0.325) < 90
        and _level(frame, 0.720, 0.321) > 228
        and 194 < _level(frame, 0.500, 0.669) < 228
    )


def is_workshop(frame):
    return (
        _level(frame, 0.687, 0.840) < 105
        and _level(frame, 0.827, 0.852) < 110
        and _level(frame, 0.625, 0.165) > 170
        and _level(frame, 0.636, 0.736) > 155
        and _level(frame, 0.720, 0.774) > 166
    )


def material_choice_info(frame):
    """Locate the selected material's magnifier in the substitution dialog."""
    if not (
        _level(frame, 0.198, 0.257) > 228
        and _level(frame, 0.797, 0.287) > 228
        and 194 < _level(frame, 0.624, 0.680) < 236
        and _level(frame, 0.775, 0.691) < 95
    ):
        return None
    left, top = 0.321, 0.469
    strip = cv2.cvtColor(crop(frame, left, top, 0.788, 0.520), cv2.COLOR_BGR2GRAY)
    _, _, components, _ = cv2.connectedComponentsWithStats((strip < 167).astype(np.uint8))
    height, width = frame.shape[:2]
    icons = [
        (left + (x + w / 2) / width, top + (y + h / 2) / height)
        for x, y, w, h, area in components[1:]
        if 0.025 * height < h < 0.036 * height and 0.88 < w / h < 1.12 and 0.58 < area / (w * h) < 0.87
    ]
    return icons[0] if len(icons) == 1 else None


def source_rows(frame):
    """The source links are full-width grey pills. An enabled arrow is darker than a padlock."""
    h = frame.shape[0]
    inside = crop(frame, 0.586, 0.382, 0.714, 0.649).mean(axis=2)
    margin = crop(frame, 0.419, 0.382, 0.423, 0.649).mean(axis=(1, 2))
    difference = margin - np.median(inside, axis=1)
    mask = (difference > 7) & (difference < 21)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    rows = []
    for top, bottom in edges.reshape(-1, 2):
        if 0.024 * h <= bottom - top <= 0.046 * h:
            y = (round(0.382 * h) + (int(top) + int(bottom)) / 2) / h
            ink = crop(frame, 0.738, y - 0.012, 0.751, y + 0.012)
            rows.append((y, np.percentile(ink, 5) < 125))
    return rows


def has_source_scroll(frame):
    bar = crop(frame, 0.776, 0.389, 0.781, 0.638).mean(axis=2)
    return np.max((bar < 180).mean(axis=0)) > 0.25


@dataclass(frozen=True)
class Card:
    title: str
    tier: str
    column: int
    total: int
    ready: bool
    x: float
    y: float  # material icon
    button_y: float
    step: int

    def same_order(self, other):
        return (self.title, self.tier, self.column, self.total) == (other.title, other.tier, other.column, other.total)


@dataclass(frozen=True)
class Detail:
    name: str
    owned: int
    buildings: tuple[str, ...]


@dataclass(frozen=True)
class Ingredient:
    x: float
    y: float
    cost: int | None
    displayed_stock: str = ""
    merged: str = ""

    def unit_cost(self, owned):
        if self.cost is not None:
            return self.cost
        # Bound only inferred per-unit costs. A whole batch can need more than 999.
        prefix = str(owned)
        required = self.merged[len(prefix) :]
        if not self.merged.startswith(prefix) or not re.fullmatch(r"[1-9][0-9]{0,2}", required):
            raise OrderReadError(f"Unreadable ingredient quantity {self.merged!r} with stock {owned}")
        return int(required)

    def matches_cost(self, expected, owned=None):
        if self.cost is not None:
            return self.cost == expected
        if owned is not None:
            return self.merged == f"{owned}{expected}"
        # A suffix is provisional until the material popup confirms the prefix.
        suffix = str(expected)
        return len(self.merged) > len(suffix) and self.merged.endswith(suffix)


@dataclass(frozen=True)
class Hop:
    item: str
    building: str
    slot: int | None


@dataclass(frozen=True)
class Route:
    card: Card
    hops: tuple[Hop, ...]


@dataclass(frozen=True)
class QueueSlot:
    y: float
    done: int
    total: int


def _matches_costs(parts, costs, quantity=1, stocks=None):
    if len(parts) != len(costs):
        return False
    if stocks is None:
        stocks = [None] * len(parts)
    return all(
        part.matches_cost(cost * quantity, owned) for part, cost, owned in zip(parts, costs, stocks, strict=True)
    )


class OrderInterface:
    def _words(self, frame, region):
        h, w = frame.shape[:2]
        return [(b.name, b.center()[0] / w, b.center()[1] / h) for b in self.ocr(*region, frame=frame, threshold=0.55)]

    def _text(self, frame, region):
        words = sorted(self._words(frame, region), key=lambda word: word[1])
        return clean("".join(word for word, _, _ in words))

    def _matches(self, key, text):
        for matcher in self.lang.home_order.matchers_for_all_locales(key):
            if isinstance(matcher, str):
                if clean(matcher).casefold() == clean(text).casefold():
                    return True
            elif matcher.search(text):
                return True
        return False

    def _wait_view(self, check, label, timeout=5):
        reason = None
        for frame in self.loop(timeout, raise_if_time_out=False):
            try:
                if check(frame):
                    return frame
            except OrderReadError as exc:
                reason = exc
            self.sleep(0.10)
        raise OrderReadError(f"Timed out waiting for {label}") from reason

    def _on_board(self, frame):
        return self.find_one(FeatureList.home_order_sell, frame=frame) is not None

    def _board(self):
        for frame in self.loop(12, raise_if_time_out=False):
            if self._on_board(frame):
                return
            if is_detail(frame):
                self.click(0.823, 0.326)
            elif material_choice_info(frame) is not None:
                self.click(0.822, 0.264)
            elif is_workshop(frame):
                self.send_key("esc")
            else:
                break
            self.sleep(0.65)
        self.ui_ensure(page_home_order)
        self._wait_view(self._on_board, "order board")

    def _board_count(self, frame):
        text = self._text(frame, (0.552, 0.080, 0.744, 0.126))
        match = re.search(r"(\d+)/(\d+)", text)
        if match and 0 <= int(match[1]) <= int(match[2]):
            return int(match[1])
        raise OrderReadError(f"Unreadable order counter {text!r}")

    def _cards(self, frame, step):
        words = self._words(frame, (0.323, 0.145, 0.967, 0.856))
        cards = []
        for text, x, y in words:
            amount = ratio(text)
            badge_y = y - 0.164
            button_y = y + 0.081
            if not amount or badge_y - 0.009 < 0.145 or button_y + 0.007 > 0.856:
                continue
            column = round((x - 0.413) / 0.158)
            if not 0 <= column < 4:
                continue
            near = sorted((word for word in words if abs(word[1] - x) < 0.072), key=lambda word: word[1])
            label = clean("".join(s for s, _, yy in near if abs(yy - badge_y) < 0.011))
            printed = next((key for key in ("normal", "intermediate", "advanced") if self._matches(key, label)), None)
            color = badge_tier(frame, x - 0.005, badge_y)
            if printed and color and printed != color:
                continue
            tier = printed or color
            title = "".join(s for s, _, yy in near if 0.019 < yy - badge_y < 0.044)
            if not tier or not title:
                continue
            have, total = amount
            button = crop(frame, x - 0.046, button_y - 0.009, x - 0.028, button_y + 0.009)
            hsv = cv2.cvtColor(button, cv2.COLOR_BGR2HSV)
            gold = ((hsv[:, :, 0] > 12) & (hsv[:, :, 0] < 37) & (hsv[:, :, 1] > 82)).mean() > 0.55
            ready = gold and have.isdigit() and int(have) >= total
            cards.append(Card(item_name(title), tier, column, total, bool(ready), x, y - 0.037, button_y, step))
        return cards

    def _board_views(self):
        self._board()
        self.scroll_relative(0.665, 0.50, 60)
        self.sleep(0.42)
        previous = None
        for step, frame in enumerate(self.loop(55, raise_if_time_out=False)):
            if not self._on_board(frame):
                raise OrderReadError("Left the order board while reading cards")
            field = cv2.resize(crop(frame, 0.325, 0.15, 0.962, 0.853), (180, 80), interpolation=cv2.INTER_AREA)
            if previous is not None and cv2.absdiff(previous, field).mean() < 1.6:
                return
            yield frame, self._cards(frame, step)
            previous = field
            self.scroll_relative(0.665, 0.50, -8)
            self.sleep(0.42)
        raise OrderReadError("Order board did not reach the bottom")

    def _scan_board(self):
        cards = []
        previous = []
        total = None
        for frame, visible in self._board_views():
            if total is None:
                total = self._board_count(frame)
            for card in visible:
                if not any(card.same_order(old) and -0.01 <= old.y - card.y < 0.42 for old in previous):
                    cards.append(card)
            if len(cards) == total:
                return cards
            previous = visible
        raise OrderReadError(f"Read {len(cards)} of {total} order cards")

    def _locate(self, card):
        self._board()
        frame = self.next_frame()
        for current in self._cards(frame, card.step):
            if current.same_order(card):
                return current
        for _, visible in self._board_views():
            for current in visible:
                if current.same_order(card):
                    return current
        raise OrderReadError(f"Order moved or disappeared: {card.title}")

    def _submit(self, card):
        current = self._locate(card)
        if not current.ready:
            return False
        before = self._board_count(self.next_frame())
        self.click(current.x, current.button_y)
        # The departing card remains clickable-looking for part of its animation.
        self._wait_view(lambda f: self._on_board(f) and self._board_count(f) == before - 1, "order delivery")
        self.log_info(f"Delivered {card.title} x{card.total}")
        return True

    def _popup_sources(self, frame):
        rows = []
        for y, enabled in source_rows(frame):
            label = self._text(frame, (0.432, y - 0.019, 0.735, y + 0.019)).lstrip("♧◊◇")
            rows.append((label, y, enabled))
        return rows

    def _building_name(self, source):
        for matcher in self.lang.home_order.matchers_for_all_locales("building_source"):
            match = matcher.search(source)
            if match:
                return item_name(match[1])
        return None

    def _source_views(self):
        previous = None
        for frame in self.loop(10, raise_if_time_out=False):
            if not is_detail(frame):
                raise OrderReadError("Material details closed while reading sources")
            panel = cv2.resize(crop(frame, 0.429, 0.388, 0.765, 0.644), (145, 72))
            if previous is not None and cv2.absdiff(previous, panel).mean() < 0.8:
                return
            yield self._popup_sources(frame)
            if not has_source_scroll(frame):
                return
            previous = panel
            self.scroll_relative(0.69, 0.563, -5)
            self.sleep(0.27)
        raise OrderReadError("Could not reach the end of the material source list")

    def _detail_name(self, frame):
        # Some material names are followed immediately by a pale equipment icon.
        # End the OCR region at the last dark letter so it cannot read the icon as kana.
        left, top, right, bottom = 0.424, 0.327, 0.770, 0.377
        title = crop(frame, left, top, right, bottom)
        columns = np.flatnonzero((title.max(axis=2) < 95).any(axis=0))
        if not columns.size:
            return ""
        right = min(right, left + (int(columns[-1]) + 1) / frame.shape[1] + 0.003)
        return item_name(self._text(frame, (left, top, right, bottom)))

    def _detail(self):
        frame = self._wait_view(lambda f: is_detail(f) or material_choice_info(f) is not None, "material details")
        if info := material_choice_info(frame):
            self.click(*info)
            self._wait_view(is_detail, "selected material details")
        if not self.wait_ui_stable(
            method="pixel",
            threshold=1,
            stable_time=0.22,
            max_wait=3,
            refresh_interval=0.07,
            box=self.box_of_screen(0.20, 0.316, 0.770, 0.378),
        ):
            raise OrderReadError("Material name and inventory did not settle")
        frame = self.next_frame()
        name = self._detail_name(frame)
        owned = self._text(frame, (0.202, 0.329, 0.337, 0.359)).replace(",", "")
        if not name or not owned.isdecimal():
            raise OrderReadError(f"Unreadable material or inventory: {name!r} {owned!r}")
        buildings = []
        for rows in self._source_views():
            for label, _, enabled in rows:
                if self._matches("external_source", label):
                    return Detail(name, int(owned), ())
                building = self._building_name(label)
                if enabled and building and building not in buildings:
                    buildings.append(building)
        return Detail(name, int(owned), tuple(buildings))

    def _close_detail(self):
        if not is_detail(self.next_frame()):
            raise OrderReadError("Expected material details before closing")
        self.click(0.823, 0.326)
        frame = self._wait_view(
            lambda f: material_choice_info(f) is not None or is_workshop(f) or self._on_board(f),
            "closed material details",
        )
        if material_choice_info(frame) is not None:
            self.click(0.822, 0.264)  # Close the selector without confirming another ingredient.
            self._wait_view(is_workshop, "recipe after material selection")

    def _workshop_names(self, frame):
        return (
            item_name(self._text(frame, (0.044, 0.144, 0.221, 0.197))),
            item_name(self._text(frame, (0.657, 0.185, 0.759, 0.226))),
        )

    def _enter_building(self, item, building):
        frame = self._wait_view(is_detail, "material sources")
        if has_source_scroll(frame):
            self.scroll_relative(0.69, 0.563, 16)
            self.sleep(0.26)
        for rows in self._source_views():
            for label, y, enabled in rows:
                if enabled and self._building_name(label) == building:
                    self.click(0.744, y)
                    return self._wait_view(
                        lambda f: is_workshop(f) and self._workshop_names(f) == (building, item),
                        f"{building} / {item}",
                        timeout=6,
                    )
        raise OrderReadError(f"No unlocked route to {building} / {item}")

    def _ingredients(self, frame):
        words = self._words(frame, (0.643, 0.343, 0.877, 0.533))
        amounts = []
        for text, x, y in words:
            if amount := ratio(text):
                amounts.append(Ingredient(x, y - 0.039, amount[1], amount[0]))
        # OCR can drop the slash or split the count across several boxes.
        # Keep unresolved digits local to an occupied socket until its popup opens.
        sockets = ((0.676, 0.334), (0.703, 0.430), (0.777, 0.457), (0.84, 0.450))
        for x, y in sockets:
            grey = cv2.cvtColor(crop(frame, x - 0.010, y - 0.014, x + 0.010, y + 0.014), cv2.COLOR_BGR2GRAY)
            number = cv2.cvtColor(crop(frame, x - 0.022, y + 0.026, x + 0.022, y + 0.053), cv2.COLOR_BGR2GRAY)
            occupied = (grey < 175).mean() > 0.07 or (number < 170).mean() > 0.028
            if not occupied or any(abs(part.x - x) < 0.030 and abs(part.y - y) < 0.025 for part in amounts):
                continue
            nearby = sorted(
                (word_x, word)
                for word, word_x, word_y in words
                if abs(word_x - x) < 0.030 and abs(word_y - (y + 0.039)) < 0.025
            )
            text = clean("".join(word for _, word in nearby))
            if amount := ratio(text):
                amounts.append(Ingredient(x, y, amount[1], amount[0]))
            elif (digits := text.replace(",", "")).isdecimal() and len(digits) >= 2:
                amounts.append(Ingredient(x, y, None, merged=digits))
            else:
                raise OrderReadError(f"Unreadable ingredient at {x:.3f}, {y:.3f}")
        if not amounts:
            raise OrderReadError("Recipe has no readable ingredient quantities")
        return sorted(amounts, key=lambda part: part.x)

    def _quantity(self, frame):
        value = self._text(frame, (0.730, 0.747, 0.797, 0.789))
        return int(value) if value.isdecimal() else None

    def _workshop_stock(self, frame):
        text = self._text(frame, (0.657, 0.220, 0.759, 0.259)).replace(",", "")
        match = re.search(r"(?<![\d.])(\d+)$", text)
        return int(match[1]) if match else None

    def _unit_ingredients(self):
        frame = self.next_frame()
        if not is_workshop(frame):
            raise OrderReadError("Expected a workshop before reading ingredients")
        if self._quantity(frame) != 1:
            self.click(0.665, 0.770)  # MIN
            frame = self._wait_view(lambda f: self._quantity(f) == 1, "one recipe unit")
        return self._ingredients(frame)

    def _open_item(self, card, slot):
        if slot is None:
            current = self._locate(card)
            self.click(current.x, current.y)
        else:
            parts = self._unit_ingredients()
            if slot >= len(parts):
                raise OrderReadError("Recipe ingredient slots changed")
            self.click(parts[slot].x, parts[slot].y)
        return self._detail()

    def _open_route(self, route):
        self._board()
        for hop in route.hops:
            detail = self._open_item(route.card, hop.slot)
            if detail.name != hop.item or hop.building not in detail.buildings:
                raise OrderReadError(f"Changed material source: {hop.item} / {hop.building}")
            self._enter_building(hop.item, hop.building)

    def _back_to_parent(self, parent):
        if not parent:
            self.send_key("esc")
            self._wait_view(self._on_board, "order board")
            return
        hop = parent[-1]
        expected = (hop.building, hop.item)
        # The first icon is the root, followed by one icon per nested recipe.
        if len(parent) <= 5:
            self.click(0.935, 0.183 + (len(parent) - 1) * 0.116)
        else:
            self.send_key("esc")
        self._wait_view(lambda f: is_workshop(f) and self._workshop_names(f) == expected, f"parent recipe {hop.item}")

    def _queue(self, frame):
        words = self._words(frame, (0.149, 0.500, 0.237, 0.874))
        slots = []
        idle = False
        for text, _, y in words:
            if self._matches("queue_idle", text):
                idle = True
            elif value := ratio(text):
                done, total = value
                if done.isdecimal() and int(done) <= total:
                    slots.append(QueueSlot(y, int(done), total))
        if not slots and not idle:
            raise OrderReadError("Could not read the building queue")
        for index in range(4):
            y = 0.540 + index * 0.092
            field = cv2.cvtColor(crop(frame, 0.156, y - 0.013, 0.197, y + 0.012), cv2.COLOR_BGR2HSV)
            gold = (field[:, :, 0] < 43) & (field[:, :, 1] > 50) & (field[:, :, 2] > 152)
            if gold.mean() > 0.028 and not any(abs(row.y - y) < 0.028 for row in slots):
                raise OrderReadError("Could not read an occupied queue slot")
        # An unreadable first occupied slot must not become an apparently empty building.
        if not slots and not any(y < 0.59 and self._matches("queue_idle", word) for word, _, y in words):
            raise OrderReadError("Could not verify the first queue slot")
        return slots

    def _batch_preview(self, quantity, costs):
        previous = None
        for frame in self.loop(5, raise_if_time_out=False):
            number = self._quantity(frame) if is_workshop(frame) else None
            settled = number == quantity or number == previous  # the game can cap a batch
            previous = number
            if number and number <= quantity and settled:
                try:
                    parts = self._ingredients(frame)
                    if _matches_costs(parts, costs, number):
                        return number, parts
                except OrderReadError:
                    pass  # The sockets redraw separately from the quantity field.
            self.sleep(0.15)
        raise OrderReadError(f"Could not verify the quantity and ingredient totals for a batch of {quantity}")

    def _start_batch(self, quantity, inputs):
        costs = tuple(cost for _, cost in inputs)
        units = self._unit_ingredients()
        if not _matches_costs(units, costs) or self._queue(self.next_frame()):
            raise OrderReadError("Recipe or building queue changed before production")
        actual = 1
        totals = units
        if quantity != 1:
            self.click(0.765, 0.770)
            for digit in str(quantity):
                self.send_key(digit)
            self.send_key("enter")
            actual, totals = self._batch_preview(quantity, costs)
        stocks = []
        for unit, part, (name, unit_cost) in zip(units, totals, inputs, strict=True):
            # A substitutable slot can keep the same cost after its material changes.
            # The details also show exact stock even when the socket says e.g. 3.7K.
            self.click(part.x, part.y)
            detail = self._detail()
            self._close_detail()
            if detail.name != name:
                raise OrderReadError(f"Recipe ingredient changed: expected {name}, found {detail.name}")
            total_cost = unit_cost * actual
            if not unit.matches_cost(unit_cost, detail.owned) or not part.matches_cost(total_cost, detail.owned):
                raise OrderReadError(f"Recipe ingredient quantity changed for {name} with stock {detail.owned}")
            if detail.owned < unit_cost * quantity:
                raise OrderReadError("Inventory fell below the reserved production quantity")
            stocks.append(detail.owned)
        frame = self._wait_view(lambda f: is_workshop(f) and self._quantity(f) == actual, "production quantity")
        if self._queue(frame) or not _matches_costs(self._ingredients(frame), costs, actual, stocks):
            raise OrderReadError("Production controls changed before confirming the batch")
        self.click(0.820, 0.839)
        self._wait_view(lambda f: any(s.total == actual for s in self._queue(f)), "confirmed production queue")
        return actual

    def _collect(self, slot):
        if slot.done <= 0:
            raise OrderReadError("No finished units to collect")
        before = self._queue(self.next_frame())
        if not any(abs(row.y - slot.y) < 0.024 and row.total == slot.total and row.done > 0 for row in before):
            raise OrderReadError("The production queue changed before collection")
        self.click(0.132, slot.y + 0.012)
        # A partial claim reduces the denominator by the number credited and leaves
        # the rest running. The numerator can advance between the read and the click.
        previous = None
        for frame in self.loop(6, raise_if_time_out=False):
            try:
                current = self._queue(frame)
            except OrderReadError:
                self.sleep(0.12)
                continue
            remaining = next((row.total for row in current if abs(row.y - slot.y) < 0.024), None)
            if len(current) < len(before):
                remaining = 0
            if remaining is not None and remaining < slot.total and remaining == previous:
                return slot.total - remaining, remaining
            previous = remaining
            self.sleep(0.12)
        raise OrderReadError("Could not confirm the quantity credited by the game")
