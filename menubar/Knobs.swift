// Menu bar sliders for the explain-check popups. Writes data/knobs.json,
// which the plugin reads before every check, so a change applies at once.
import AppKit

let root = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("explainer-rl")
let knobsURL = root.appendingPathComponent("data/knobs.json")
let statusURL = root.appendingPathComponent("data/status.json")

// Same defaults and ranges as KNOB_DEFAULTS / readKnobs in explain-check/hooks/policy.ts.
struct Knob {
    let key: String, lo: Double, hi: Double, step: Double, def: Double
    let label: (Double) -> String
}
let knobs: [Knob] = [
    Knob(key: "askChance", lo: 0, hi: 1, step: 0.05, def: 0.4,
         label: { "Ask about \(Int(($0 * 100).rounded()))% of long replies" }),
    Knob(key: "ratingShare", lo: 0, hi: 1, step: 0.05, def: 0.5,
         label: { "Quick 1-5 rating: \(Int(($0 * 100).rounded()))% of checks" }),
    Knob(key: "minGapMinutes", lo: 0, hi: 60, step: 1, def: 5,
         label: { $0 == 0 ? "No wait between checks" : "Wait \(Int($0)) min between checks" }),
    Knob(key: "maxPerDay", lo: 1, hi: 100, step: 1, def: 40,
         label: { "At most \(Int($0)) checks a day" }),
]

func readJSON(_ url: URL) -> [String: Any] {
    guard let d = try? Data(contentsOf: url),
          let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return [:] }
    return j
}

final class SliderRow: NSView {
    let knob: Knob
    let text = NSTextField(labelWithString: "")
    let slider = NSSlider()
    var onChange: (() -> Void)?

    init(_ knob: Knob) {
        self.knob = knob
        super.init(frame: NSRect(x: 0, y: 0, width: 280, height: 50))
        text.frame = NSRect(x: 18, y: 28, width: 250, height: 17)
        text.font = .menuFont(ofSize: 13)
        slider.frame = NSRect(x: 16, y: 4, width: 250, height: 22)
        slider.minValue = knob.lo
        slider.maxValue = knob.hi
        slider.isContinuous = true
        slider.target = self
        slider.action = #selector(moved)
        addSubview(text)
        addSubview(slider)
    }
    required init?(coder: NSCoder) { fatalError() }

    var value: Double {
        get { (slider.doubleValue / knob.step).rounded() * knob.step }
        set { slider.doubleValue = newValue; text.stringValue = knob.label(value) }
    }

    @objc func moved() {
        text.stringValue = knob.label(value)
        onChange?()
    }
}

final class App: NSObject, NSApplicationDelegate, NSMenuDelegate {
    let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
    let menu = NSMenu()
    var rows: [SliderRow] = []
    let pause = NSMenuItem(title: "Pause checks", action: #selector(togglePause), keyEquivalent: "")
    let abLine = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    var paused = false

    func applicationDidFinishLaunching(_ n: Notification) {
        item.button?.image = NSImage(systemSymbolName: "slider.horizontal.3", accessibilityDescription: "Explanation checks")
        menu.delegate = self
        let title = NSMenuItem(title: "Explanation checks", action: nil, keyEquivalent: "")
        title.isEnabled = false
        menu.addItem(title)
        for k in knobs {
            let row = SliderRow(k)
            row.onChange = { [weak self] in self?.save() }
            rows.append(row)
            let mi = NSMenuItem()
            mi.view = row
            menu.addItem(mi)
        }
        pause.target = self
        menu.addItem(pause)
        menu.addItem(.separator())
        abLine.isEnabled = false
        menu.addItem(abLine)
        let dash = NSMenuItem(title: "Open dashboard", action: #selector(openDashboard), keyEquivalent: "")
        dash.target = self
        menu.addItem(dash)
        menu.addItem(.separator())
        menu.addItem(NSMenuItem(title: "Quit", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"))
        item.menu = menu
        load()
        if !FileManager.default.fileExists(atPath: knobsURL.path) { save() }
    }

    // Picks up edits made elsewhere (the file, another copy) each time the menu opens.
    func menuWillOpen(_ m: NSMenu) { load() }

    func load() {
        let j = readJSON(knobsURL)
        for r in rows { r.value = (j[r.knob.key] as? Double) ?? r.knob.def }
        paused = (j["paused"] as? Bool) ?? false
        pause.state = paused ? .on : .off
        let detail = (readJSON(statusURL)["detail"] as? String) ?? "no status yet"
        abLine.title = "Now: " + detail
        item.button?.appearsDisabled = paused
    }

    func save() {
        var j: [String: Any] = [:]
        for r in rows { j[r.knob.key] = r.value }
        j["paused"] = paused
        guard let d = try? JSONSerialization.data(withJSONObject: j, options: [.prettyPrinted, .sortedKeys]) else { return }
        try? d.write(to: knobsURL, options: .atomic)
    }

    @objc func togglePause() {
        paused.toggle()
        pause.state = paused ? .on : .off
        item.button?.appearsDisabled = paused
        save()
    }

    @objc func openDashboard() {
        NSWorkspace.shared.open(URL(string: "http://127.0.0.1:8765")!)
    }
}

let app = NSApplication.shared
let delegate = App()
app.delegate = delegate
app.setActivationPolicy(.accessory)  // menu bar only, no Dock icon
app.run()
