import AVFoundation
import Flutter
import UIKit

@main
@objc class AppDelegate: FlutterAppDelegate, FlutterImplicitEngineDelegate {
  override func application(
    _ application: UIApplication,
    didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
  ) -> Bool {
    return super.application(application, didFinishLaunchingWithOptions: launchOptions)
  }

  func didInitializeImplicitFlutterEngine(_ engineBridge: FlutterImplicitEngineBridge) {
    GeneratedPluginRegistrant.register(with: engineBridge.pluginRegistry)
    registerAudioRoute(engineBridge.pluginRegistry)
  }

  /// 통화 출력 경로 (수화부 / 스피커 / 블루투스·유선). lib/audio_route.dart 가 부른다.
  /// 카테고리 옵션의 defaultToSpeaker 와 선호 입력만 바꾸고, 모드는 그대로 둔다.
  private func registerAudioRoute(_ registry: FlutterPluginRegistry) {
    guard let registrar = registry.registrar(forPlugin: "VoiceGuardAudioRoute") else { return }
    let channel = FlutterMethodChannel(name: "voiceguard/audio_route",
                                       binaryMessenger: registrar.messenger())
    channel.setMethodCallHandler { call, result in
      let session = AVAudioSession.sharedInstance()
      switch call.method {
      case "routes":
        var options: [[String: String]] = [
          ["id": "receiver", "name": "iPhone", "type": "receiver"],
          ["id": "speaker", "name": "스피커", "type": "speaker"],
        ]
        let external: Set<AVAudioSession.Port> = [.bluetoothHFP, .headsetMic, .usbAudio, .carAudio]
        for input in session.availableInputs ?? [] where external.contains(input.portType) {
          options.append(["id": input.uid, "name": input.portName,
                          "type": input.portType == .bluetoothHFP ? "bluetooth" : "wired"])
        }
        var current = "receiver"
        if let out = session.currentRoute.outputs.first {
          switch out.portType {
          case .builtInSpeaker: current = "speaker"
          case .builtInReceiver: current = "receiver"
          default: current = session.currentRoute.inputs.first?.uid ?? out.uid
          }
        }
        result(["current": current, "options": options])

      case "keepAwake":
        // 통화 중 화면 자동 잠금 끄기. 잠금으로 앱이 멈추면 마이크·채널이 멈춰 통화가 끊긴 것처럼 보인다.
        let on = (call.arguments as? [String: Any])?["on"] as? Bool ?? false
        UIApplication.shared.isIdleTimerDisabled = on
        result(nil)

      case "setRoute":
        guard let args = call.arguments as? [String: Any], let id = args["id"] as? String else {
          result(FlutterMethodNotImplemented)
          return
        }
        do {
          var options = session.categoryOptions
          if id == "speaker" { options.insert(.defaultToSpeaker) } else { options.remove(.defaultToSpeaker) }
          try session.setCategory(.playAndRecord, mode: session.mode, options: options)
          let inputs = session.availableInputs ?? []
          if id == "speaker" || id == "receiver" {
            if let mic = inputs.first(where: { $0.portType == .builtInMic }) {
              try session.setPreferredInput(mic)
            }
            try session.overrideOutputAudioPort(id == "speaker" ? .speaker : .none)
          } else if let port = inputs.first(where: { $0.uid == id }) {
            try session.overrideOutputAudioPort(.none)
            try session.setPreferredInput(port)
          } else {
            result(FlutterError(code: "AUDIO_ROUTE", message: "없는 경로: \(id)", details: nil))
            return
          }
          result(nil)
        } catch {
          result(FlutterError(code: "AUDIO_ROUTE", message: error.localizedDescription, details: nil))
        }

      default:
        result(FlutterMethodNotImplemented)
      }
    }
  }
}
