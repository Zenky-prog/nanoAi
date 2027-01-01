from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field


class BoardSpec(BaseModel):
    """Hardware pinout and electrical specification for a microcontroller board."""

    id: str
    name: str
    logic_voltage: float
    max_pin_current_ma: int
    power_pins: tuple[str, ...]
    digital_pins: tuple[str, ...]
    pwm_pins: tuple[str, ...]
    analog_pins: tuple[str, ...]
    input_only_pins: tuple[str, ...] = ()
    i2c_pins: tuple[str, str]
    uart_pins: tuple[str, str]
    wokwi_type: str


BOARD_CATALOG: dict[str, BoardSpec] = {
    "arduino_uno": BoardSpec(
        id="arduino_uno",
        name="Arduino Uno",
        logic_voltage=5.0,
        max_pin_current_ma=20,
        power_pins=("5V", "3V3", "VIN", "GND"),
        digital_pins=tuple(f"D{i}" for i in range(14)),
        pwm_pins=("D3", "D5", "D6", "D9", "D10", "D11"),
        analog_pins=tuple(f"A{i}" for i in range(6)),
        i2c_pins=("A4", "A5"),
        uart_pins=("D0", "D1"),
        wokwi_type="wokwi-arduino-uno",
    ),
    "arduino_nano": BoardSpec(
        id="arduino_nano",
        name="Arduino Nano",
        logic_voltage=5.0,
        max_pin_current_ma=20,
        power_pins=("5V", "3V3", "VIN", "GND"),
        digital_pins=tuple(f"D{i}" for i in range(14)),
        pwm_pins=("D3", "D5", "D6", "D9", "D10", "D11"),
        analog_pins=tuple(f"A{i}" for i in range(8)),
        input_only_pins=("A6", "A7"),
        i2c_pins=("A4", "A5"),
        uart_pins=("D0", "D1"),
        wokwi_type="wokwi-arduino-nano",
    ),
    "esp32": BoardSpec(
        id="esp32",
        name="ESP32",
        logic_voltage=3.3,
        max_pin_current_ma=12,
        power_pins=("3V3", "5V", "VIN", "GND"),
        digital_pins=(
            "GPIO1",
            "GPIO2",
            "GPIO3",
            "GPIO4",
            "GPIO5",
            "GPIO12",
            "GPIO13",
            "GPIO14",
            "GPIO15",
            "GPIO16",
            "GPIO17",
            "GPIO18",
            "GPIO19",
            "GPIO21",
            "GPIO22",
            "GPIO23",
            "GPIO25",
            "GPIO26",
            "GPIO27",
            "GPIO32",
            "GPIO33",
            "GPIO34",
            "GPIO35",
            "GPIO36",
            "GPIO39",
        ),
        pwm_pins=(
            "GPIO2",
            "GPIO4",
            "GPIO5",
            "GPIO12",
            "GPIO13",
            "GPIO14",
            "GPIO15",
            "GPIO16",
            "GPIO17",
            "GPIO18",
            "GPIO19",
            "GPIO21",
            "GPIO22",
            "GPIO23",
            "GPIO25",
            "GPIO26",
            "GPIO27",
            "GPIO32",
            "GPIO33",
        ),
        analog_pins=("GPIO32", "GPIO33", "GPIO34", "GPIO35", "GPIO36", "GPIO39"),
        input_only_pins=("GPIO34", "GPIO35", "GPIO36", "GPIO39"),
        i2c_pins=("GPIO21", "GPIO22"),
        uart_pins=("GPIO3", "GPIO1"),
        wokwi_type="board-esp32-devkit-c-v4",
    ),
}


class ComponentSpec(BaseModel):
    id: str = ""
    name: str
    qty: int = 1
    spec: str = ""


class WireSpec(BaseModel):
    source: str = Field(alias="from")
    target: str = Field(alias="to")
    color: str = "Blue"

    model_config = {"populate_by_name": True}

    def to_wire_dict(self) -> dict[str, str]:
        return {"from": self.source, "to": self.target, "color": self.color}


class DRCCheck(BaseModel):
    status: Literal["pass", "warn", "error"]
    rule: str
    detail: str


class ArduinoDesign(BaseModel):
    title: str
    board: str = "Arduino Uno"
    board_id: str = "arduino_uno"
    preset: str = "temp_alarm"
    components: list[ComponentSpec] = Field(default_factory=list)
    wires: list[WireSpec] = Field(default_factory=list)
    checks: list[DRCCheck] = Field(default_factory=list)
    sketch: str = ""

    def to_payload(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "board": self.board,
            "board_id": self.board_id,
            "preset": self.preset,
            "components": [c.model_dump() for c in self.components],
            "wires": [w.to_wire_dict() for w in self.wires],
            "checks": [c.model_dump() for c in self.checks],
            "sketch": self.sketch,
            "has_errors": any(c.status == "error" for c in self.checks),
        }


def resolve_board(board_hint: str) -> BoardSpec:
    """Resolve a free-text board name (Uno, Nano, ESP32) into a BoardSpec."""
    lower = board_hint.lower()
    if "esp32" in lower or "esp-32" in lower:
        return BOARD_CATALOG["esp32"]
    if "nano" in lower:
        return BOARD_CATALOG["arduino_nano"]
    return BOARD_CATALOG["arduino_uno"]


_PIN_TOKEN_RE = re.compile(
    r"\b(GPIO\d+|IO\d+|D\d+|A\d+|3\.3V|3V3|5V|VIN|GND|SDA|SCL)\b",
    re.IGNORECASE,
)


def _normalize_pin(raw_pin: str, board: BoardSpec) -> str:
    token = raw_pin.upper().replace("3.3V", "3V3")
    if token == "SDA":
        return board.i2c_pins[0]
    if token == "SCL":
        return board.i2c_pins[1]
    if board.id == "esp32":
        if token.startswith("IO") and token[2:].isdigit():
            return f"GPIO{token[2:]}"
        if token.startswith("D") and token[1:].isdigit():
            return f"GPIO{token[1:]}"
    elif token.startswith("GPIO") and token[4:].isdigit():
        return f"D{token[4:]}"
    return token


def _extract_board_pin(endpoint: str, board: BoardSpec) -> str | None:
    match = _PIN_TOKEN_RE.search(endpoint)
    if not match:
        return None
    return _normalize_pin(match.group(1), board)


def validate_arduino_design(design: ArduinoDesign) -> list[DRCCheck]:
    """Run deterministic electrical and pinout Design Rule Checks (DRC) on any circuit."""
    board = resolve_board(design.board or design.board_id)
    valid_pins = set(board.power_pins) | set(board.digital_pins) | set(board.analog_pins)
    i2c_set = set(board.i2c_pins)
    power_set = set(board.power_pins)

    checks: list[DRCCheck] = []
    invalid_pins: list[str] = []
    signal_pin_usage: dict[str, list[str]] = {}
    input_only_violations: list[str] = []
    pwm_violations: list[str] = []
    uart_warnings: list[str] = []
    voltage_issues: list[str] = []

    output_keywords = ("led", "servo", "relay", "buzzer", "motor", "trig", "output", "anode")
    pwm_keywords = ("servo", "pwm", "motor", "dimmer")

    for wire in design.wires:
        pin = _extract_board_pin(wire.source, board)
        if pin is None:
            continue
        if pin not in valid_pins:
            invalid_pins.append(pin)
            continue

        target_lower = f"{wire.target} {wire.color}".lower()
        if pin not in power_set:
            if pin not in i2c_set:
                signal_pin_usage.setdefault(pin, []).append(wire.target)
            if pin in board.input_only_pins and any(k in target_lower for k in output_keywords):
                input_only_violations.append(f"{pin} -> {wire.target}")
            if any(k in target_lower for k in pwm_keywords) and pin not in board.pwm_pins:
                pwm_violations.append(f"{pin} -> {wire.target}")
            if pin in board.uart_pins and "serial.begin" in design.sketch.lower():
                uart_warnings.append(f"{pin} ({wire.target})")

        if board.logic_voltage <= 3.3:
            if pin == "5V" and "level shift" not in target_lower and "vin" not in target_lower:
                voltage_issues.append(
                    f"5V power wired to '{wire.target}' on 3.3V {board.name} "
                    "(ensure 3.3V signal safety or level shifter)."
                )
            elif "5v only" in target_lower or "5v signal" in target_lower:
                voltage_issues.append(
                    f"5V signal '{wire.target}' cannot connect directly "
                    f"to 3.3V {board.name} pin {pin}."
                )

    # 1. Pin existence
    if invalid_pins:
        bad_list = ", ".join(sorted(set(invalid_pins)))
        checks.append(
            DRCCheck(
                status="error",
                rule="Valid Board Pins",
                detail=f"Pin(s) {bad_list} do not exist on {board.name}.",
            )
        )
    else:
        checks.append(
            DRCCheck(
                status="pass",
                rule="Valid Board Pins",
                detail=(
                    f"All referenced pins exist on {board.name} ({board.logic_voltage:g}V logic)."
                ),
            )
        )

    # 2. Pin conflicts
    conflicts = {p: targets for p, targets in signal_pin_usage.items() if len(targets) > 1}
    if conflicts:
        desc = "; ".join(f"{p} shared by {', '.join(t)}" for p, t in sorted(conflicts.items()))
        checks.append(
            DRCCheck(
                status="error",
                rule="Pin Conflicts",
                detail=f"Conflicting signal assignments: {desc}.",
            )
        )
    else:
        checks.append(
            DRCCheck(
                status="pass",
                rule="Pin Conflicts",
                detail="No overlapping GPIO signal assignments detected.",
            )
        )

    # 3. Input-only pins
    if input_only_violations:
        checks.append(
            DRCCheck(
                status="error",
                rule="Input-Only Pin Guard",
                detail=(
                    f"{board.name} cannot drive outputs on input-only pin(s): "
                    f"{', '.join(input_only_violations)}."
                ),
            )
        )

    # 4. PWM capability
    if pwm_violations:
        checks.append(
            DRCCheck(
                status="error",
                rule="PWM Pin Capability",
                detail=(
                    f"PWM actuator wired to non-PWM pin(s) on {board.name}: "
                    f"{', '.join(pwm_violations)}. Use {', '.join(board.pwm_pins[:6])}."
                ),
            )
        )

    # 5. Voltage safety
    if voltage_issues:
        checks.append(
            DRCCheck(
                status="error" if any("cannot connect" in v for v in voltage_issues) else "warn",
                rule="Voltage Compatibility",
                detail=" ".join(voltage_issues),
            )
        )
    else:
        checks.append(
            DRCCheck(
                status="pass",
                rule="Voltage Compatibility",
                detail=f"Power and signal rails match {board.name} {board.logic_voltage:g}V logic.",
            )
        )

    # 6. LED current-limiting resistor
    all_text = " ".join(
        [c.name + " " + c.spec for c in design.components]
        + [w.source + " " + w.target for w in design.wires]
    ).lower()
    has_led = bool(re.search(r"\bled\b", all_text)) and "oled" not in all_text
    has_resistor = any(tok in all_text for tok in ("resistor", "ohm", "ω", "220", "330", "470"))
    if has_led:
        if has_resistor:
            checks.append(
                DRCCheck(
                    status="pass",
                    rule="LED Current Limit",
                    detail=(
                        f"Current-limiting resistor protects LED and keeps current within "
                        f"{board.name} {board.max_pin_current_ma}mA GPIO limit."
                    ),
                )
            )
        else:
            checks.append(
                DRCCheck(
                    status="error",
                    rule="LED Current Limit",
                    detail=(
                        f"Missing series resistor for LED! Add a 220Ω–330Ω resistor to stay "
                        f"below {board.name}'s {board.max_pin_current_ma}mA pin limit."
                    ),
                )
            )

    # 7. UART serial overlap warning
    if uart_warnings:
        checks.append(
            DRCCheck(
                status="warn",
                rule="USB Serial Pin Notice",
                detail=(
                    f"Using UART pin(s) {', '.join(uart_warnings)} alongside Serial.begin() "
                    "can interfere with USB uploads."
                ),
            )
        )

    return checks


def synthesize_arduino_offline(prompt: str) -> ArduinoDesign:
    """Deterministic offline Arduino design synthesizer for Uno, Nano, and ESP32."""
    lower = prompt.lower()
    board = resolve_board(prompt)
    power_rail = "3V3" if board.logic_voltage <= 3.3 else "5V"

    if "ultrasonic" in lower or "distance" in lower or "servo" in lower or "gate" in lower:
        trig = "GPIO18" if board.id == "esp32" else "D9"
        echo = "GPIO19" if board.id == "esp32" else "D10"
        servo_pin = "GPIO13" if board.id == "esp32" else "D6"
        trig_num = trig.replace("GPIO", "").replace("D", "")
        echo_num = echo.replace("GPIO", "").replace("D", "")
        servo_num = servo_pin.replace("GPIO", "").replace("D", "")
        servo_lib = "ESP32Servo.h" if board.id == "esp32" else "Servo.h"
        design = ArduinoDesign(
            title=f"{board.name} Distance Gate (HC-SR04 + Servo)",
            board=board.name,
            board_id=board.id,
            preset="distance",
            components=[
                ComponentSpec(
                    id="board",
                    name=board.name,
                    qty=1,
                    spec=f"{board.logic_voltage:g}V logic · max {board.max_pin_current_ma}mA/pin",
                ),
                ComponentSpec(
                    id="hcsr04",
                    name="HC-SR04 Ultrasonic Sensor",
                    qty=1,
                    spec=f"TRIG {trig} / ECHO {echo}",
                ),
                ComponentSpec(
                    id="servo",
                    name="SG90 Micro Servo",
                    qty=1,
                    spec=f"PWM signal {servo_pin}",
                ),
            ],
            wires=[
                WireSpec(
                    **{
                        "from": f"{board.name} {power_rail}",
                        "to": "HC-SR04 VCC + Servo VCC",
                        "color": f"Red ({power_rail})",
                    }
                ),
                WireSpec(
                    **{
                        "from": f"{board.name} GND",
                        "to": "HC-SR04 GND + Servo GND",
                        "color": "Black (GND)",
                    }
                ),
                WireSpec(
                    **{
                        "from": f"{board.name} {trig}",
                        "to": "HC-SR04 TRIG",
                        "color": "Blue (Digital)",
                    }
                ),
                WireSpec(
                    **{
                        "from": f"{board.name} {echo}",
                        "to": "HC-SR04 ECHO",
                        "color": "Teal (Digital)",
                    }
                ),
                WireSpec(
                    **{
                        "from": f"{board.name} {servo_pin}",
                        "to": "SG90 Servo Signal (PWM)",
                        "color": "Amber (PWM)",
                    }
                ),
            ],
            sketch=(
                f"#include <{servo_lib}>\n\n"
                f"const int TRIG_PIN = {trig_num};\n"
                f"const int ECHO_PIN = {echo_num};\n"
                f"const int SERVO_PIN = {servo_num};\n"
                "Servo gateServo;\n\n"
                "void setup() {\n"
                "  Serial.begin(9600);\n"
                "  pinMode(TRIG_PIN, OUTPUT);\n"
                "  pinMode(ECHO_PIN, INPUT);\n"
                "  gateServo.attach(SERVO_PIN);\n"
                "  gateServo.write(0);\n"
                "}\n\n"
                "void loop() {\n"
                "  digitalWrite(TRIG_PIN, LOW);\n"
                "  delayMicroseconds(2);\n"
                "  digitalWrite(TRIG_PIN, HIGH);\n"
                "  delayMicroseconds(10);\n"
                "  digitalWrite(TRIG_PIN, LOW);\n"
                "  long cm = pulseIn(ECHO_PIN, HIGH) * 0.034 / 2;\n"
                '  Serial.print("Distance: ");\n'
                "  Serial.print(cm);\n"
                '  Serial.println(" cm");\n'
                "  gateServo.write(cm > 0 && cm < 20 ? 90 : 0);\n"
                "  delay(250);\n"
                "}\n"
            ),
        )
    else:
        dht_pin = "GPIO4" if board.id == "esp32" else "D2"
        led_pin = "GPIO2" if board.id == "esp32" else "D13"
        dht_num = dht_pin.replace("GPIO", "").replace("D", "")
        led_num = led_pin.replace("GPIO", "").replace("D", "")
        res_val = "220Ω"
        design = ArduinoDesign(
            title=f"{board.name} Overheat Alarm (DHT22 + Red LED)",
            board=board.name,
            board_id=board.id,
            preset="temp_alarm",
            components=[
                ComponentSpec(
                    id="board",
                    name=board.name,
                    qty=1,
                    spec=f"{board.logic_voltage:g}V logic · max {board.max_pin_current_ma}mA/pin",
                ),
                ComponentSpec(
                    id="dht22",
                    name="DHT22 Temp Sensor",
                    qty=1,
                    spec=f"{power_rail} · DATA {dht_pin}",
                ),
                ComponentSpec(
                    id="res220",
                    name=f"{res_val} Resistor",
                    qty=1,
                    spec="1/4W LED current limiter",
                ),
                ComponentSpec(
                    id="led",
                    name="Red 5mm LED",
                    qty=1,
                    spec=f"Connected via {led_pin}",
                ),
            ],
            wires=[
                WireSpec(
                    **{
                        "from": f"{board.name} {power_rail}",
                        "to": "DHT22 VCC",
                        "color": f"Red ({power_rail})",
                    }
                ),
                WireSpec(
                    **{
                        "from": f"{board.name} GND",
                        "to": "DHT22 GND + LED Cathode",
                        "color": "Black (GND)",
                    }
                ),
                WireSpec(
                    **{
                        "from": f"{board.name} {dht_pin}",
                        "to": "DHT22 DATA",
                        "color": "Blue (Data)",
                    }
                ),
                WireSpec(
                    **{
                        "from": f"{board.name} {led_pin}",
                        "to": f"{res_val} Resistor -> LED Anode",
                        "color": "Amber (Output)",
                    }
                ),
            ],
            sketch=(
                "#include <DHT.h>\n\n"
                f"#define DHTPIN {dht_num}\n"
                "#define DHTTYPE DHT22\n"
                f"const int LED_PIN = {led_num};\n"
                "const float LIMIT_C = 35.0;\n\n"
                "DHT dht(DHTPIN, DHTTYPE);\n\n"
                "void setup() {\n"
                "  Serial.begin(9600);\n"
                "  pinMode(LED_PIN, OUTPUT);\n"
                "  dht.begin();\n"
                "}\n\n"
                "void loop() {\n"
                "  float tempC = dht.readTemperature();\n"
                "  if (!isnan(tempC)) {\n"
                "    bool alarm = tempC >= LIMIT_C;\n"
                "    digitalWrite(LED_PIN, alarm ? HIGH : LOW);\n"
                '    Serial.print("TEMP:");\n'
                "    Serial.print(tempC, 1);\n"
                '    Serial.println(alarm ? " ALERT" : " OK");\n'
                "  }\n"
                "  delay(1000);\n"
                "}\n"
            ),
        )

    design.checks = validate_arduino_design(design)
    return design


def export_wokwi_diagram(design: ArduinoDesign) -> dict[str, Any]:
    """Generate a valid Wokwi diagram.json structure for simulation on wokwi.com."""
    board = resolve_board(design.board or design.board_id)
    parts: list[dict[str, Any]] = [
        {"type": board.wokwi_type, "id": "mcu", "top": 0, "left": 0, "attrs": {}}
    ]
    connections: list[list[Any]] = []

    if design.preset == "distance":
        parts.extend(
            [
                {
                    "type": "wokwi-hc-sr04",
                    "id": "ultrasonic1",
                    "top": -110,
                    "left": 240,
                    "attrs": {},
                },
                {"type": "wokwi-servo", "id": "servo1", "top": 90, "left": 250, "attrs": {}},
            ]
        )
        pwr = "3V3" if board.id == "esp32" else "5V"
        trig = "18" if board.id == "esp32" else "9"
        echo = "19" if board.id == "esp32" else "10"
        pwm = "13" if board.id == "esp32" else "6"
        connections.extend(
            [
                [f"mcu:{pwr}", "ultrasonic1:VCC", "red", []],
                ["mcu:GND.1", "ultrasonic1:GND", "black", []],
                [f"mcu:{trig}", "ultrasonic1:TRIG", "blue", []],
                [f"mcu:{echo}", "ultrasonic1:ECHO", "cyan", []],
                [f"mcu:{pwr}", "servo1:V+", "red", []],
                ["mcu:GND.1", "servo1:GND", "black", []],
                [f"mcu:{pwm}", "servo1:PWM", "orange", []],
            ]
        )
    else:
        parts.extend(
            [
                {"type": "wokwi-dht22", "id": "dht1", "top": -100, "left": 250, "attrs": {}},
                {
                    "type": "wokwi-resistor",
                    "id": "r1",
                    "top": 90,
                    "left": 210,
                    "attrs": {"value": "220"},
                },
                {
                    "type": "wokwi-led",
                    "id": "led1",
                    "top": 60,
                    "left": 320,
                    "attrs": {"color": "red"},
                },
            ]
        )
        pwr = "3V3" if board.id == "esp32" else "5V"
        dht_pin = "4" if board.id == "esp32" else "2"
        led_pin = "2" if board.id == "esp32" else "13"
        connections.extend(
            [
                [f"mcu:{pwr}", "dht1:VCC", "red", []],
                ["mcu:GND.1", "dht1:GND", "black", []],
                [f"mcu:{dht_pin}", "dht1:SDA", "blue", []],
                [f"mcu:{led_pin}", "r1:1", "orange", []],
                ["r1:2", "led1:A", "orange", []],
                ["mcu:GND.1", "led1:C", "black", []],
            ]
        )

    return {
        "version": 1,
        "author": "nanoAi Master Manager",
        "editor": "wokwi",
        "parts": parts,
        "connections": connections,
        "dependencies": {},
    }


def export_bom_markdown(design: ArduinoDesign) -> str:
    """Render a clean printable Markdown Bill of Materials, wiring table, and DRC report."""
    lines = [
        f"# {design.title}",
        "",
        f"- **Board:** {design.board}",
        "",
        "## Bill of Materials (Parts List)",
        "| Qty | Component | Notes |",
        "|---:|---|---|",
    ]
    for comp in design.components:
        lines.append(f"| {comp.qty} | {comp.name} | {comp.spec} |")

    lines.extend(
        [
            "",
            "## Step-by-Step Wiring",
            "| # | From | To | Wire |",
            "|---:|---|---|---|",
        ]
    )
    for idx, wire in enumerate(design.wires, start=1):
        lines.append(f"| {idx} | {wire.source} | {wire.target} | {wire.color} |")

    lines.extend(["", "## Electrical & Pinout Safety Checks"])
    for chk in design.checks:
        icon = "PASS" if chk.status == "pass" else chk.status.upper()
        lines.append(f"- **[{icon}] {chk.rule}:** {chk.detail}")

    lines.extend(["", "## Arduino Sketch (`.ino`)", "```cpp", design.sketch.rstrip(), "```", ""])
    return "\n".join(lines)
