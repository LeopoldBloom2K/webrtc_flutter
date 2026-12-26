import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/painting.dart' show FontFeature;
import 'package:flutter/services.dart' show HapticFeedback, SystemUiOverlayStyle;
import 'package:permission_handler/permission_handler.dart';

import 'audio_relay.dart';
import 'audio_route.dart';
import 'server_config.dart';
import 'signaling_client.dart';
import 'webrtc_manager.dart';
import 'vocalcrypt_service.dart';

// Bug #1: 수신/발신 대기 상태 포함한 완전한 상태머신
enum CallState { idle, calling, incomingCall, connecting, inCall }

// 통화 화면 색 (다크)
const _kBg = Color(0xFF0F0F12);
const _kCard = Color(0xFF1A1A1F);
const _kCardBorder = Color(0xFF2A2A30);
const _kField = Color(0xFF2C2C32);
const _kSub = Color(0xFF8E8E93);
const _kGreen = Color(0xFF34C759);
const _kOrange = Color(0xFFFF9F0A);
const _kRed = Color(0xFFFF453A);
const _kBlue = Color(0xFF8E8CFF);

class CallScreen extends StatefulWidget {
  const CallScreen({
    super.key,
    this.name = '',
    AbstractSignalingClient? signalingClient,
    AbstractWebRTCManager? webRTCManager,
    this.initialServerUrl = kDefaultServerUrl,
    this.microphonePermissionChecker,
    this.audioRelayFactory,
    this.onServerUrlChanged,
  }) : _signalingClient = signalingClient,
       _webRTCManager = webRTCManager;

  final String name;
  final AbstractSignalingClient? _signalingClient;
  final AbstractWebRTCManager? _webRTCManager;
  final String initialServerUrl;

  /// 테스트에서 permission_handler 플러그인 없이 권한 결과를 주입한다.
  /// null이면 실제 Permission.microphone.request()를 사용한다.
  final Future<bool> Function()? microphonePermissionChecker;

  /// 테스트에서 마이크·재생·소켓 없이 통화 흐름을 검증하도록 음성 중계를 주입한다.
  /// null 이면 실제 [AudioRelay] 를 쓴다.
  final AbstractAudioRelay Function(Uri url, String sessionId, String role)?
      audioRelayFactory;

  /// 서버 연결에 성공한 주소를 첫 화면(서버 설정)에 돌려준다.
  /// 통화 화면에서 주소를 고쳐 연결해도 다음 통화에 같은 주소가 쓰이게 하기 위함.
  final ValueChanged<String>? onServerUrlChanged;

  @override
  State<CallScreen> createState() => _CallScreenState();
}

class _CallScreenState extends State<CallScreen> {
  late final AbstractSignalingClient _signalingClient;
  late final AbstractWebRTCManager _webRTCManager;
  late final TextEditingController _serverUrlController;

  CallState _callState = CallState.idle;

  // VocalCrypt 상태
  VocalCryptStatus _vcStatus = VocalCryptStatus.idle;
  String _vcMessage = '';
  bool _serverConnected = false;
  String _statusMessage = '서버에 연결 중...';
  AudioStats? _latestAudioStats;

  /// 서버가 보낸 상대방 목소리 판정 (마지막 값)
  DetectStatus? _detect;

  // 통화 음성 중계. session_start 에서 만들고 통화가 끝나면 정지한다.
  AbstractAudioRelay? _relay;

  // 통화 중 버튼 상태. 통화가 끝나면 처음 값으로 돌아간다.
  bool _muted = false;
  String _route = 'speaker'; // 출력 경로. record 가 통화 시작 때 스피커(defaultToSpeaker)로 연다
  bool _devOpen = false; // 개발자 정보 펼침
  bool _detectOn = true; // 통화 중 AI 탐지 표시 켜기/끄기 (확정 뒤 알고도 통화를 이어갈 때). 서버 판정은 계속된다
  int? _riskMax; // 이번 통화에서 가장 높았던 위험도 (확정 뒤 '지금 위험도'가 내려가도 근거를 보여주기 위함)

  String _callDuration = '00:00';
  DateTime? _callStartTime;
  Timer? _callTimer;
  // 통화 중일 때만 파형 활성화
  @override
  void initState() {
    super.initState();
    _signalingClient = widget._signalingClient ?? SignalingClient();
    _webRTCManager =
        widget._webRTCManager ??
        WebRTCManager(
          vocalCryptService: VocalCryptService(
            serverUrl: httpBaseOf(widget.initialServerUrl),
            targetSnr: 22.0,
          ),
          vocalCryptEnabled: true,
        );
    _serverUrlController = TextEditingController(text: widget.initialServerUrl);
    _setupSignalingCallbacks();

    // VocalCrypt 상태 콜백
    _webRTCManager.onVocalCryptStatus = (status, message) {
      if (!mounted) return;
      setState(() {
        _vcStatus = status;
        _vcMessage = message;
      });
    };

    _signalingClient.connect(_serverUrlController.text);
  }

  // ── 시그널링 콜백 설정 ──────────────────────────────────────────────────

  void _setupSignalingCallbacks() {
    _signalingClient.onConnected = () {
      if (!mounted) return;
      widget.onServerUrlChanged?.call(_serverUrlController.text.trim());
      setState(() {
        _serverConnected = true;
        _statusMessage = '통화 연결 대기';
      });
    };

    // Bug #5 대응: SignalingClient 내부의 intentionalDisconnect 플래그가
    //   dispose() 시점 콜백을 억제하므로, 여기서는 mounted 체크만 추가.
    _signalingClient.onDisconnected = () {
      if (!mounted) return;
      _stopRelay();
      setState(() {
        _serverConnected = false;
        _callState = CallState.idle;
        _statusMessage = '서버 연결 끊김';
      });
    };

    _signalingClient.onMessage = (message) async {
      if (!mounted) return;
      switch (message['type'] as String?) {
        case 'call_request':
          _onCallRequest();
        case 'call_accept':
          await _onCallAccepted();
        case 'call_reject':
          _onCallRejected();
        case 'call_cancel':
          _onCallCancelled();
        case 'hang_up':
          _onRemoteHangUp();
        case 'session_start':
          await _onSessionStart(message);
        case 'session_end':
          _onSessionEnd();
      }
    };
  }

  // ── VocalCrypt 보호 실행 ─────────────────────────────────────────────────

  // 16kHz / 48kHz 비교 측정 모드. 측정이 끝나면 false 로 되돌린다.
  // true 면 보호 버튼이 두 샘플레이트를 차례로 녹음·보호하고 결과를 비교한다.
  static const bool kCompareSampleRates = true;

  Future<void> _runVocalCrypt() async {
    if (kCompareSampleRates) {
      await _runSampleRateComparison();
      return;
    }
    final result = await _webRTCManager.captureAndProtect(durationSeconds: 3);
    if (result == null && mounted) {
      setState(() {
        _vcStatus = VocalCryptStatus.error;
        _vcMessage = 'VocalCrypt를 지원하지 않는 환경입니다';
      });
    }
  }

  /// 같은 마이크로 16kHz 와 48kHz 를 차례로 녹음해 보호 결과를 비교한다.
  /// 상세 수치는 logcat 의 [VocalCrypt/비교] 줄에 남는다.
  Future<void> _runSampleRateComparison() async {
    final results =
        await _webRTCManager.compareSampleRates(durationSeconds: 3);
    if (!mounted) return;
    if (results.isEmpty) {
      setState(() {
        _vcStatus = VocalCryptStatus.error;
        _vcMessage = 'VocalCrypt를 지원하지 않는 환경입니다';
      });
      return;
    }
    final parts = <String>[];
    for (final entry in results.entries) {
      final r = entry.value;
      if (r == null || !r.success) {
        parts.add('${entry.key}Hz 실패(${r?.errorMessage ?? '-'})');
      } else {
        parts.add('${entry.key}Hz '
            'SNR ${r.serverSnrDb?.toStringAsFixed(1) ?? '-'}dB '
            '서버 ${r.serverProcessingMs?.toStringAsFixed(0) ?? '-'}ms '
            '왕복 ${r.processingTimeMs?.toStringAsFixed(0) ?? '-'}ms');
      }
    }
    setState(() {
      _vcStatus = VocalCryptStatus.done;
      _vcMessage = parts.join('\n');
    });
  }

  // ── 발신 흐름 ───────────────────────────────────────────────────────────

  // Bug #1: CALLING 상태 + call_request 전송
  Future<void> _startCall() async {
    // 마이크 권한은 걸기 전에 확인한다. 상대가 받으면 곧바로 음성 채널을 연다.
    if (!await _ensureMicPermission()) return;
    if (!mounted || _callState != CallState.idle) return;
    setState(() {
      _callState = CallState.calling;
      _statusMessage = '전화 거는 중...';
    });
    _signalingClient.sendCallRequest();
  }

  void _cancelCall() {
    _signalingClient.sendCallCancel();
    setState(() {
      _callState = CallState.idle;
      _statusMessage = '통화 취소됨';
    });
  }

  Future<void> _onCallAccepted() async {
    // Bug #6: call_accept 수신 시 먼저 CONNECTING으로 전환.
    // 음성 채널은 서버가 바로 뒤이어 보내는 session_start 에서 연다.
    if (!mounted || _callState != CallState.calling) return;
    setState(() {
      _callState = CallState.connecting;
      _statusMessage = '연결 중...';
    });
  }

  void _onCallRejected() {
    if (!mounted) return;
    setState(() {
      _callState = CallState.idle;
      _statusMessage = '상대방이 거절했습니다';
    });
  }

  // ── 수신 흐름 ───────────────────────────────────────────────────────────

  // Bug #1: INCOMING_CALL 상태 UI 진입
  void _onCallRequest() {
    if (!mounted || _callState != CallState.idle) return;
    setState(() {
      _callState = CallState.incomingCall;
      _statusMessage = '전화가 왔습니다';
    });
  }

  Future<void> _acceptCall() async {
    // 권한을 먼저 확인한다. call_accept 를 보내면 서버가 곧바로 session_start 를
    // 보내고, 그때 마이크를 연다. 거부하면 발신자가 기다리지 않도록 거절을 보낸다.
    if (!await _ensureMicPermission()) {
      _signalingClient.sendCallReject();
      return;
    }
    if (!mounted || _callState != CallState.incomingCall) return;
    setState(() {
      _callState = CallState.connecting;
      _statusMessage = '연결 중...';
    });
    _signalingClient.sendCallAccept();
  }

  void _rejectCall() {
    _signalingClient.sendCallReject();
    setState(() {
      _callState = CallState.idle;
      _statusMessage = '통화 거절됨';
    });
  }

  void _onCallCancelled() {
    if (!mounted) return;
    setState(() {
      _callState = CallState.idle;
      _statusMessage = '상대방이 취소했습니다';
    });
  }

  // ── 마이크 권한 ──────────────────────────────────────────────────────────

  /// 거부되면 IDLE 로 되돌리고 안내한다.
  Future<bool> _ensureMicPermission() async {
    final bool granted;
    if (widget.microphonePermissionChecker != null) {
      granted = await widget.microphonePermissionChecker!();
    } else {
      final status = await Permission.microphone.request();
      granted = status.isGranted;
    }
    if (!granted && mounted) {
      setState(() {
        _callState = CallState.idle;
        _statusMessage = '마이크 권한이 필요합니다';
      });
    }
    return granted;
  }

  // ── 통화 음성 (서버 경유) ────────────────────────────────────────────────
  //
  //   내 마이크 → 서버(VocalCrypt) → 상대 스피커,  상대 마이크 → 서버 → 내 스피커
  //   상대가 듣는 소리는 언제나 서버에서 보호된 음성이다.

  Future<void> _onSessionStart(Map<String, dynamic> message) async {
    final sessionId = message['session_id'] as String?;
    final role = message['role'] as String?;
    if (_callState != CallState.connecting || _relay != null) return;
    if (sessionId == null || role == null) return;

    final url = Uri.parse(_serverUrlController.text).replace(path: '/audio');
    final relay = widget.audioRelayFactory?.call(url, sessionId, role) ??
        AudioRelay(url: url, sessionId: sessionId, role: role);
    relay.onStats = (stats) {
      if (!mounted || _relay != relay) return;
      setState(() => _latestAudioStats = stats);
    };
    relay.onClosed = (reason) {
      if (!mounted || _relay != relay) return;
      debugPrint('[Relay] 통화 중 끊김: $reason');
      _endCall(sendHangUp: true);
      setState(() => _statusMessage = '음성 채널이 끊겼습니다');
    };
    relay.onDetect = (status) {
      if (!mounted || _relay != relay) return;
      debugPrint('[Detect] ${status.speaker} t=${status.t.toStringAsFixed(0)}s '
          '${status.state}  위험 ${status.riskLevel ?? '-'}  '
          'LLR ${status.llr?.toStringAsFixed(2) ?? '-'}  (${status.chunks}청크)');
      final firstAlert = status.isAi && !(_detect?.isAi ?? false);
      setState(() {
        _detect = status;
        final r = status.riskLevel;
        if (r != null && r > (_riskMax ?? -1)) _riskMax = r;
      });
      if (firstAlert && _detectOn) _onAiDetected(status);
    };
    _relay = relay;

    try {
      await relay.start();
    } catch (e) {
      debugPrint('[Relay] 시작 실패: $e');
      if (_relay != relay) return; // 시작하는 사이에 통화가 이미 끝남
      _endCall(sendHangUp: true);
      if (mounted) setState(() => _statusMessage = '음성 채널 연결 실패');
      return;
    }
    if (!mounted || _relay != relay) return;
    setState(() {
      _callState = CallState.inCall;
      _statusMessage = '통화 중';
    });
    _startCallTimer();
    unawaited(AudioRoute.keepAwake(true)); // 통화 중 화면이 꺼져 앱이 멈추지 않게
  }

  void _onSessionEnd() {
    if (!mounted || _callState == CallState.idle) return;
    _endCall(sendHangUp: false);
  }

  void _stopRelay() {
    final relay = _relay;
    _relay = null;
    if (relay != null) unawaited(relay.stop());
  }

  // ── 통화 타이머 ──────────────────────────────────────────────────────────

  void _startCallTimer() {
    _callStartTime = DateTime.now();
    _callTimer?.cancel();
    _callTimer = Timer.periodic(const Duration(seconds: 1), (_) {
      if (!mounted) {
        _callTimer?.cancel();
        return;
      }
      final d = DateTime.now().difference(_callStartTime!);
      final h = d.inHours;
      final m = (d.inMinutes % 60).toString().padLeft(2, '0');
      final s = (d.inSeconds % 60).toString().padLeft(2, '0');
      setState(() => _callDuration = h > 0 ? '$h:$m:$s' : '$m:$s');
    });
  }

  // ── 통화 종료 ────────────────────────────────────────────────────────────

  void _hangUp() => _endCall(sendHangUp: true);

  /// 통화 중 AI 탐지 끄기/켜기. 앱의 표시·알림만 바꾸고 서버 판정과 기록은 그대로 둔다.
  /// 다시 켜면 서버의 현재 판정(확정이면 확정)이 바로 보인다.
  void _setDetectOn(bool on) {
    HapticFeedback.selectionClick();
    setState(() => _detectOn = on);
  }

  /// 상대방 목소리가 AI 로 확정됐을 때 통화당 한 번 불린다: 진동 + 안내 창.
  void _onAiDetected(DetectStatus status) {
    debugPrint('[Detect] AI 음성 확정 (${status.speaker}, ${status.t.toStringAsFixed(0)}초)');
    HapticFeedback.heavyImpact();
    showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        icon: const Icon(Icons.gpp_bad, color: _kRed, size: 40),
        title: const Text('AI 음성으로 확정되었습니다'),
        content: const Text(
          '상대방 목소리가 AI로 만든 목소리로 판단됩니다.\n\n'
          '· 송금, 계좌번호, 인증번호 요청에 응하지 마세요\n'
          '· 전화를 끊고, 알고 있는 번호로 직접 다시 걸어 확인하세요',
          style: TextStyle(height: 1.5),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('계속 통화'),
          ),
          FilledButton(
            style: FilledButton.styleFrom(backgroundColor: _kRed),
            onPressed: () {
              Navigator.pop(ctx);
              _hangUp();
            },
            child: const Text('통화 종료'),
          ),
        ],
      ),
    );
  }

  /// 비전공자용 설명 (보호 카드의 i 버튼)
  void _showDetectHelp() {
    Widget item(Color c, String t, String d) => Padding(
          padding: const EdgeInsets.only(bottom: 12),
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Container(
                margin: const EdgeInsets.only(top: 5),
                width: 10,
                height: 10,
                decoration: BoxDecoration(color: c, shape: BoxShape.circle),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Text.rich(
                  TextSpan(children: [
                    TextSpan(text: '$t  ', style: const TextStyle(fontWeight: FontWeight.w700)),
                    TextSpan(text: d, style: const TextStyle(color: Color(0xFFB0B0B8))),
                  ]),
                  style: const TextStyle(fontSize: 14, height: 1.45, color: Colors.white),
                ),
              ),
            ],
          ),
        );
    showModalBottomSheet<void>(
      context: context,
      backgroundColor: _kCard,
      isScrollControlled: true,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
      ),
      builder: (ctx) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(20, 20, 20, 8),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text('AI 음성 탐지는 이렇게 판단해요',
                  style: TextStyle(fontSize: 17, fontWeight: FontWeight.w700, color: Colors.white)),
              const SizedBox(height: 6),
              const Text('통화 상대의 목소리를 1초마다 듣고, 여러 초를 평균 내어 결정합니다.',
                  style: TextStyle(fontSize: 13, color: _kSub)),
              const SizedBox(height: 16),
              item(_kGreen, '사람 목소리', 'AI로 만든 흔적이 보이지 않아요.'),
              item(_kOrange, 'AI 음성 의심', '최근 5초가 AI 쪽이에요. 대화 내용에 주의하세요.'),
              item(_kRed, 'AI 음성 확정', '최근 15초가 AI 쪽이에요. 확정은 통화가 끝날 때까지 유지돼요.'),
              const Divider(color: _kCardBorder, height: 24),
              item(_kSub, '위험도 (0~10)',
                  '최근 5초가 얼마나 AI 쪽에 가까운지예요. 0~5는 사람 쪽, 6~10은 의심 수준. 확정된 뒤에는 통화 중 가장 높았던 값을 보여줘요.'),
              item(_kSub, '이럴 땐', '확정이 뜨면 송금·인증번호 요청에 응하지 말고, 알고 있는 번호로 다시 걸어 확인하세요.'),
            ],
          ),
        ),
      ),
    );
  }

  void _onRemoteHangUp() {
    if (!mounted) return;
    _endCall(sendHangUp: false);
    // setState는 _endCall 내부에서 호출하므로 추가 setState 없이 덮어쓰기
    setState(() => _statusMessage = '상대방이 통화를 종료했습니다');
  }

  void _endCall({required bool sendHangUp}) {
    _callTimer?.cancel();
    _callTimer = null;
    unawaited(AudioRoute.keepAwake(false));
    if (sendHangUp) _signalingClient.sendHangUp();
    _stopRelay();
    if (!mounted) return;
    setState(() {
      _callState = CallState.idle;
      _statusMessage = '통화 종료됨';
      _latestAudioStats = null;
      _detect = null;
      _callDuration = '00:00';
      _muted = false;
      _route = 'speaker';
      _riskMax = null;
      _detectOn = true;
    });
  }

  @override
  void dispose() {
    _callTimer?.cancel();
    unawaited(AudioRoute.keepAwake(false));
    _stopRelay();
    _signalingClient.disconnect();
    _webRTCManager.close(); // isClosed 중복 호출 안전 처리됨
    _serverUrlController.dispose();
    super.dispose();
  }

  // ── 통화 중 버튼 (스피커·음소거) ─────────────────────────────────────────

  /// 음소거: 마이크 대신 무음을 보낸다. 통화가 끝나면 풀린다.
  void _toggleMute() {
    final relay = _relay;
    if (relay == null) return;
    setState(() => _muted = !_muted);
    relay.muted = _muted;
  }

  /// 스피커 버튼. iPhone 통화 앱처럼 블루투스·유선 기기가 있으면 출력 경로 목록을 띄우고,
  /// 없으면 스피커 ↔ 수화부만 바꾼다. 바꾸지 못하면(안드로이드 등) 표시를 그대로 둔다.
  Future<void> _onSpeakerTap() async {
    if (_relay == null) return;
    final routes = await AudioRoute.routes();
    if (!mounted) return;
    String? next;
    if (routes != null && routes.hasExternal) {
      next = await _pickRoute(routes);
    } else {
      next = _route == 'receiver' ? 'speaker' : 'receiver';
    }
    if (next == null || _relay == null) return;
    if (await AudioRoute.setRoute(next) && mounted) {
      setState(() => _route = next!);
    }
  }

  /// 출력 경로 목록 (아래에서 올라오는 시트). 고른 경로의 id, 닫으면 null.
  Future<String?> _pickRoute(AudioRoutes routes) {
    return showModalBottomSheet<String>(
      context: context,
      backgroundColor: _kCard,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
      ),
      builder: (ctx) => SafeArea(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Padding(
              padding: EdgeInsets.fromLTRB(20, 18, 20, 8),
              child: Text(
                '오디오',
                style: TextStyle(
                  fontSize: 15,
                  fontWeight: FontWeight.w600,
                  color: Colors.white,
                ),
              ),
            ),
            for (final o in routes.options)
              ListTile(
                leading: Icon(_routeIcon(o.type), color: Colors.white),
                title: Text(o.name, style: const TextStyle(color: Colors.white)),
                trailing: o.id == routes.current
                    ? const Icon(Icons.check, color: _kGreen)
                    : null,
                onTap: () => Navigator.pop(ctx, o.id),
              ),
            const SizedBox(height: 8),
          ],
        ),
      ),
    );
  }

  static IconData _routeIcon(String type) => switch (type) {
        'receiver' => Icons.phone_iphone,
        'bluetooth' => Icons.bluetooth_audio,
        'wired' => Icons.headset,
        _ => Icons.volume_up,
      };

  // ── UI ──────────────────────────────────────────────────────────────────

  @override
  Widget build(BuildContext context) {
    final inCall = _callState == CallState.inCall;
    final waiting = _callState == CallState.calling ||
        _callState == CallState.connecting;
    // 주소 입력 중 키보드가 올라오면 아래 고정 버튼을 숨겨 화면이 넘치지 않게 한다.
    final keyboardOpen = MediaQuery.viewInsetsOf(context).bottom > 0;
    return Scaffold(
      backgroundColor: _kBg,
      appBar: AppBar(
        backgroundColor: _kBg,
        foregroundColor: Colors.white,
        elevation: 0,
        scrolledUnderElevation: 0,
        surfaceTintColor: Colors.transparent,
        systemOverlayStyle: SystemUiOverlayStyle.light,
        toolbarHeight: 44,
      ),
      body: SafeArea(
        top: false,
        child: Column(
          children: [
            Expanded(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(20, 4, 20, 16),
                child: Column(
                  children: [
                    // ── 1. 상태 + 이름 ───────────────────────────
                    Text(
                      _statusMessage,
                      style: TextStyle(
                        fontSize: 15,
                        color: _serverConnected ? _kGreen : _kSub,
                      ),
                      textAlign: TextAlign.center,
                    ),
                    const SizedBox(height: 10),
                    Text(
                      widget.name.isNotEmpty ? widget.name : '알 수 없는 번호',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        fontSize: 30,
                        fontWeight: FontWeight.w700,
                        color: Colors.white,
                      ),
                      textAlign: TextAlign.center,
                    ),
                    SizedBox(
                      height: 36,
                      child: Center(
                        child: inCall
                            ? Text(
                                _callDuration,
                                style: const TextStyle(
                                  fontSize: 20,
                                  fontWeight: FontWeight.w300,
                                  color: _kSub,
                                  letterSpacing: 2,
                                  fontFeatures: [FontFeature.tabularFigures()],
                                ),
                              )
                            : waiting
                                ? const SizedBox(
                                    width: 16,
                                    height: 16,
                                    child: CircularProgressIndicator(
                                      strokeWidth: 2,
                                      color: _kSub,
                                    ),
                                  )
                                : null,
                      ),
                    ),
                    const SizedBox(height: 18),
                    // ── 2. 탐지 상태 알약 ─────────────────────────
                    _buildDetectPill(),
                    const SizedBox(height: 14),
                    // ── 3. 시그널링 서버 (연결 전에만. 연결 후엔 개발자 정보로) ──
                    if (!_serverConnected) ...[
                      _buildServerCard(),
                      const SizedBox(height: 14),
                    ],
                    // ── 4. 딥보이스 보호 카드 (판정·위험도) ──────────
                    _buildProtectCard(),
                    const SizedBox(height: 8),
                    // ── 5. 개발자 정보 (접힘) ─────────────────────
                    _buildDevPanel(),
                  ],
                ),
              ),
            ),
            if (!keyboardOpen) ...[
              // ── 6. 스피커·키패드·음소거 ───────────────────────
              _buildInCallButtons(),
              const SizedBox(height: 28),
              // ── 7. 발신/수신/종료 ─────────────────────────────
              _buildCallControls(),
              const SizedBox(height: 20),
            ],
          ],
        ),
      ),
    );
  }

  /// 상단 알약: 통화 전엔 대기, 통화 중엔 서버 판정(사람 / 의심 / 확정).
  Widget _buildDetectPill() {
    final state = _callState != CallState.inCall
        ? 'idle'
        : _detectOn
            ? (_detect?.state ?? 'analyzing')
            : 'off';
    final (String text, Color color) = switch (state) {
      'idle' => ('보이스피싱 탐지 대기', _kBlue),
      'human' => ('사람 목소리', _kGreen),
      'ai_suspected' => ('AI 음성 의심', _kOrange),
      'ai_detected' => ('AI 음성 확정 · 보이스피싱 주의', _kRed),
      'off' => ('AI 탐지 꺼짐', _kSub),
      _ => ('상대방 목소리 분석 중', _kBlue),
    };
    final alert = state == 'ai_suspected' || state == 'ai_detected';
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 13),
      decoration: BoxDecoration(
        color: alert ? Color.alphaBlend(color.withValues(alpha: 0.14), _kCard) : _kCard,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(
          color: alert ? color.withValues(alpha: 0.7) : _kCardBorder,
        ),
      ),
      child: Row(
        children: [
          Icon(Icons.graphic_eq, color: color, size: 20),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              text,
              style: TextStyle(
                fontSize: 15,
                fontWeight: FontWeight.w600,
                color: alert ? color : Colors.white,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildServerCard() {
    return Container(
      width: double.infinity,
      decoration: BoxDecoration(
        color: _kCard,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: _kCardBorder),
      ),
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            '시그널링 서버',
            style: TextStyle(
              color: Colors.white,
              fontSize: 15,
              fontWeight: FontWeight.w600,
            ),
          ),
          const SizedBox(height: 4),
          const Text(
            '통화 연결에 사용할 서버 주소',
            style: TextStyle(color: _kSub, fontSize: 12),
          ),
          const SizedBox(height: 12),
          Row(
            children: [
              Expanded(
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 12),
                  decoration: BoxDecoration(
                    color: _kField,
                    borderRadius: BorderRadius.circular(10),
                  ),
                  child: Text(
                    _serverUrlController.text,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(color: Colors.white, fontSize: 13),
                  ),
                ),
              ),
              const SizedBox(width: 8),
              ElevatedButton(
                onPressed: _serverConnected
                    ? null
                    : () => _signalingClient.connect(_serverUrlController.text),
                style: ElevatedButton.styleFrom(
                  backgroundColor: _kField,
                  foregroundColor: Colors.white,
                  disabledBackgroundColor: _kGreen.withValues(alpha: 0.2),
                  disabledForegroundColor: _kGreen,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 16,
                    vertical: 12,
                  ),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(10),
                  ),
                  elevation: 0,
                ),
                child: Text(_serverConnected ? '연결됨' : '다시 연결'),
              ),
            ],
          ),
          if (!_serverConnected) ...[
            const SizedBox(height: 8),
            const Text(
              '주소는 첫 화면에서 바꿀 수 있습니다.',
              style: TextStyle(color: _kSub, fontSize: 12),
            ),
          ],
        ],
      ),
    );
  }

  /// 딥보이스 보호 카드: 통화 중 상대방 목소리 판정과 위험도(0~10).
  Widget _buildProtectCard() {
    final inCall = _callState == CallState.inCall;
    final off = inCall && !_detectOn;
    final d = inCall && !off ? _detect : null;
    final color = off ? _kSub : switch (d?.state) {
      'ai_detected' => _kRed,
      'ai_suspected' => _kOrange,
      _ => _kGreen,
    };
    final message = !inCall
        ? '음성 연결 후 탐지 결과가 표시됩니다.'
        : off
            ? 'AI 탐지를 껐습니다. 다시 켜면 현재 판정이 바로 표시됩니다.'
            : switch (d?.state) {
            'human' => '사람 목소리로 판단됩니다.',
            'ai_suspected' => 'AI로 만든 목소리가 의심됩니다. 대화 내용에 주의하세요.',
            'ai_detected' => 'AI로 만든 목소리로 확정되었습니다. 송금이나 개인정보 요청에 응하지 마세요.',
            _ => '상대방 목소리를 분석하고 있습니다.',
          };
    final confirmed = d?.state == 'ai_detected';
    final risk = confirmed ? (_riskMax ?? d?.riskLevel) : d?.riskLevel;
    // 위험도 = 10·sigmoid(5초 평균 − 기준): 5 이하 사람 쪽, 6 이상 의심 수준. 빨강은 확정에만.
    final riskColor = confirmed
        ? _kRed
        : (risk ?? 0) > 5
            ? _kOrange
            : _kGreen;
    final riskLabel = confirmed ? '통화 중 최고 위험도' : '현재 위험도 (최근 5초)';
    final riskExtra = !confirmed && _riskMax != null && risk != null && _riskMax! > risk
        ? '  · 최고 $_riskMax'
        : '';
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.fromLTRB(16, 14, 16, 16),
      decoration: BoxDecoration(
        color: Color.alphaBlend(color.withValues(alpha: 0.07), _kCard),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: color.withValues(alpha: 0.6)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(Icons.shield, color: color, size: 20),
              const SizedBox(width: 8),
              const Text(
                '딥보이스 보호',
                style: TextStyle(
                  fontSize: 15,
                  fontWeight: FontWeight.w600,
                  color: Colors.white,
                ),
              ),
              IconButton(
                onPressed: _showDetectHelp,
                icon: const Icon(Icons.info_outline, size: 18, color: _kSub),
                tooltip: '판단 방법 설명',
                visualDensity: VisualDensity.compact,
                padding: EdgeInsets.zero,
                constraints: const BoxConstraints(minWidth: 32, minHeight: 32),
              ),
              const Spacer(),
              if (inCall) ...[
                Text(
                  _detectOn ? '보호 중' : '꺼짐',
                  style: TextStyle(
                    fontSize: 12,
                    fontWeight: FontWeight.w700,
                    color: color,
                  ),
                ),
                const SizedBox(width: 4),
                SizedBox(
                  height: 28,
                  child: FittedBox(
                    child: Switch(
                      value: _detectOn,
                      onChanged: _setDetectOn,
                      materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    ),
                  ),
                ),
              ] else
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                  decoration: BoxDecoration(
                    color: color.withValues(alpha: 0.15),
                    borderRadius: BorderRadius.circular(10),
                  ),
                  child: Text(
                    '대기 중',
                    style: TextStyle(
                      fontSize: 11,
                      fontWeight: FontWeight.w700,
                      color: color,
                    ),
                  ),
                ),
            ],
          ),
          const SizedBox(height: 12),
          Text(
            message,
            style: const TextStyle(
              fontSize: 16,
              fontWeight: FontWeight.w600,
              color: Colors.white,
              height: 1.35,
            ),
          ),
          if (risk != null) ...[
            const SizedBox(height: 14),
            Row(
              children: [
                Text(riskLabel, style: const TextStyle(fontSize: 12, color: _kSub)),
                const Spacer(),
                Text(
                  '$risk / 10$riskExtra',
                  style: TextStyle(
                    fontSize: 13,
                    fontWeight: FontWeight.w700,
                    color: riskColor,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 6),
            ClipRRect(
              borderRadius: BorderRadius.circular(4),
              child: LinearProgressIndicator(
                value: risk / 10,
                minHeight: 6,
                backgroundColor: _kField,
                color: riskColor,
              ),
            ),
          ],
        ],
      ),
    );
  }

  /// 시연 화면에서는 접어 두는 개발용 정보: 서버 주소, 판정 수치, 송수신 통계,
  /// VocalCrypt 단독 시험.
  Widget _buildDevPanel() {
    final d = _detect;
    final inCall = _callState == CallState.inCall;
    return Column(
      children: [
        TextButton.icon(
          onPressed: () => setState(() => _devOpen = !_devOpen),
          icon: Icon(_devOpen ? Icons.expand_less : Icons.expand_more, size: 18),
          label: const Text('개발자 정보', style: TextStyle(fontSize: 12)),
          style: TextButton.styleFrom(foregroundColor: _kSub),
        ),
        if (_devOpen) ...[
          if (_serverConnected) ...[
            _buildServerCard(),
            const SizedBox(height: 12),
          ],
          if (inCall && d != null) ...[
            Text(
              '판정 ${d.state}   위험 ${d.riskLevel ?? '-'}/10   '
              'LLR ${d.llr?.toStringAsFixed(2) ?? '-'}   (${d.chunks}초 분석)',
              style: const TextStyle(
                fontSize: 11,
                fontFamily: 'monospace',
                color: _kSub,
              ),
            ),
            const SizedBox(height: 8),
          ],
          if (inCall && _latestAudioStats != null) ...[
            _buildAudioStatsCard(_latestAudioStats!),
            const SizedBox(height: 12),
          ],
          _buildVocalCryptCard(),
        ],
      ],
    );
  }

  /// 스피커·키패드·음소거. 통화 중에만 누를 수 있다. 키패드는 모양만.
  Widget _buildInCallButtons() {
    final active = _callState == CallState.inCall && _relay != null;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 40),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          _circleToggle(
            icon: _route == 'speaker' || _route == 'receiver'
                ? Icons.volume_up
                : Icons.bluetooth_audio,
            label: '스피커',
            on: active && _route != 'receiver',
            onTap: active ? _onSpeakerTap : null,
          ),
          _circleToggle(
            icon: Icons.dialpad,
            label: '키패드',
            on: false,
            onTap: null,
            dim: !active,
          ),
          _circleToggle(
            icon: Icons.mic_off,
            label: '음소거',
            on: active && _muted,
            onTap: active ? _toggleMute : null,
          ),
        ],
      ),
    );
  }

  Widget _circleToggle({
    required IconData icon,
    required String label,
    required bool on,
    required VoidCallback? onTap,
    bool? dim,
  }) {
    return Opacity(
      opacity: (dim ?? onTap == null) ? 0.5 : 1.0,
      child: GestureDetector(
        onTap: onTap,
        behavior: HitTestBehavior.opaque,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: 64,
              height: 64,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: on ? Colors.white : _kField,
              ),
              child: Icon(icon, size: 26, color: on ? Colors.black : Colors.white),
            ),
            const SizedBox(height: 8),
            Text(label, style: const TextStyle(fontSize: 12, color: Colors.white)),
          ],
        ),
      ),
    );
  }

  Widget _buildCallControls() {
    switch (_callState) {
      case CallState.idle:
        return _serverConnected
            ? _roundAction(
                label: '발신',
                icon: Icons.phone,
                color: _kGreen,
                onPressed: _startCall,
              )
            : const SizedBox(
                height: 96,
                child: Center(
                  child: Text(
                    '서버에 연결 후 통화할 수 있습니다',
                    style: TextStyle(color: _kSub),
                  ),
                ),
              );

      case CallState.calling:
        return _roundAction(
          label: '취소',
          icon: Icons.call_end,
          color: _kRed,
          onPressed: _cancelCall,
        );

      case CallState.incomingCall:
        // Bug #1: 수신 UI — 받기 / 거절
        return Row(
          mainAxisAlignment: MainAxisAlignment.spaceEvenly,
          children: [
            _roundAction(
              label: '거절',
              icon: Icons.call_end,
              color: _kRed,
              onPressed: _rejectCall,
            ),
            _roundAction(
              label: '받기',
              icon: Icons.phone,
              color: _kGreen,
              onPressed: _acceptCall,
            ),
          ],
        );

      case CallState.connecting:
      case CallState.inCall:
        return _roundAction(
          label: '종료',
          icon: Icons.call_end,
          color: _kRed,
          onPressed: _hangUp,
        );
    }
  }

  // ── VocalCrypt 단독 시험 카드 (개발자 정보 안) ─────────────────────────────
  Widget _buildVocalCryptCard() {
    final Color color;
    final IconData icon;

    switch (_vcStatus) {
      case VocalCryptStatus.idle:
        color = _kSub;
        icon = Icons.shield_outlined;
      case VocalCryptStatus.recording:
        color = _kOrange;
        icon = Icons.mic;
      case VocalCryptStatus.processing:
        color = const Color(0xFF0A84FF);
        icon = Icons.sync;
      case VocalCryptStatus.done:
        color = _kGreen;
        icon = Icons.verified_user;
      case VocalCryptStatus.error:
        color = _kRed;
        icon = Icons.error_outline;
    }

    final bool isRunning =
        _vcStatus == VocalCryptStatus.recording ||
        _vcStatus == VocalCryptStatus.processing;
    // 통화 중에는 음성 중계가 마이크를 쓰고 있으므로 막는다.
    final bool canRun = _serverConnected && _relay == null;

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
      decoration: BoxDecoration(
        color: _kCard,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: color.withValues(alpha: 0.35)),
      ),
      child: Row(
        children: [
          Icon(icon, color: color, size: 22),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const Text(
                      'VocalCrypt 단독 시험',
                      style: TextStyle(
                        fontSize: 13,
                        fontWeight: FontWeight.w600,
                        color: Colors.white,
                      ),
                    ),
                    const SizedBox(width: 6),
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6,
                        vertical: 2,
                      ),
                      decoration: BoxDecoration(
                        color: color.withValues(alpha: 0.15),
                        borderRadius: BorderRadius.circular(4),
                      ),
                      child: Text(
                        _vcStatus.name.toUpperCase(),
                        style: TextStyle(
                          fontSize: 9,
                          color: color,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 2),
                Text(
                  _vcMessage.isNotEmpty
                      ? _vcMessage
                      : _vcStatus == VocalCryptStatus.idle
                      ? '통화 전 음성을 보호하세요'
                      : _vcStatus == VocalCryptStatus.done
                      ? '음성 보호 완료'
                      : '',
                  style: const TextStyle(fontSize: 11, color: _kSub),
                ),
              ],
            ),
          ),
          const SizedBox(width: 8),
          if (isRunning)
            SizedBox(
              width: 20,
              height: 20,
              child: CircularProgressIndicator(strokeWidth: 2, color: color),
            )
          else
            TextButton(
              onPressed: canRun ? _runVocalCrypt : null,
              style: TextButton.styleFrom(
                foregroundColor: color,
                padding: const EdgeInsets.symmetric(
                  horizontal: 12,
                  vertical: 6,
                ),
                minimumSize: Size.zero,
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              ),
              child: Text(
                _vcStatus == VocalCryptStatus.done ? '재보호' : '시작',
                style: TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w600,
                  color: canRun ? color : _kSub,
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildAudioStatsCard(AudioStats stats) {
    final txOk = stats.sentDelta > 0;
    final rxOk = stats.speakerActive;
    final borderColor = stats.isStalled
        ? _kRed
        : (txOk || rxOk)
        ? _kGreen
        : _kOrange;

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      decoration: BoxDecoration(
        color: _kCard,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: borderColor, width: 1.5),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            '🎤 Mic: ${stats.micLevel.toStringAsFixed(4)}  📤 Sent: +${stats.sentDelta} pkts',
            style: TextStyle(
              fontSize: 11,
              fontFamily: 'monospace',
              color: txOk ? _kGreen : _kOrange,
            ),
          ),
          const SizedBox(height: 4),
          Text(
            '🔊 ${stats.speakerActive ? "ACTIVE" : "SILENT"}  📥 Recv: +${stats.receivedDelta} pkts  +${stats.bytesReceivedDelta} B',
            style: TextStyle(
              fontSize: 11,
              fontFamily: 'monospace',
              color: rxOk ? _kGreen : _kRed,
            ),
          ),
          if (stats.isStalled) ...[
            const SizedBox(height: 4),
            const Text(
              '⚠️  STALL: 패킷 미흐름 — 마이크 권한/서버 음성 채널 확인',
              style: TextStyle(
                fontSize: 11,
                fontFamily: 'monospace',
                color: _kRed,
              ),
            ),
          ],
        ],
      ),
    );
  }

  /// 원형 통화 버튼 + 아래 이름. 이름을 눌러도 동작한다.
  Widget _roundAction({
    required String label,
    required IconData icon,
    required Color color,
    required VoidCallback onPressed,
  }) {
    return Semantics(
      button: true,
      label: label,
      child: GestureDetector(
        onTap: onPressed,
        behavior: HitTestBehavior.opaque,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: 72,
              height: 72,
              decoration: BoxDecoration(shape: BoxShape.circle, color: color),
              child: Icon(icon, size: 32, color: Colors.white),
            ),
            const SizedBox(height: 8),
            Text(label, style: const TextStyle(fontSize: 13, color: _kSub)),
          ],
        ),
      ),
    );
  }
}

class _WavePainter extends CustomPainter {
  const _WavePainter({
    required this.isPowerOn,
    required this.frequency,
    required this.phase,
  }) : audioLevel = 0.0;

  final bool isPowerOn;
  final double frequency;
  final double phase;
  final double audioLevel;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = isPowerOn ? Colors.black : const Color(0xFFC7C7CC)
      ..strokeWidth = isPowerOn ? 3 : 2
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round;

    final path = Path();

    if (!isPowerOn) {
      const idleAmplitude = 8.0;
      const idleWaveCount = 3.0;
      for (double x = 0; x <= size.width; x++) {
        final y =
            size.height / 2 +
            math.sin((x / size.width) * math.pi * idleWaveCount) *
                idleAmplitude;
        if (x == 0) {
          path.moveTo(x, y);
        } else {
          path.lineTo(x, y);
        }
      }
    } else {
      final waveCount = (frequency / 100).clamp(2.0, 12.0);
      // audioLevel=0 → 8px(무음), audioLevel=1 → 42px(최대)
      final amplitude = 8.0 + audioLevel * 34.0;

      for (double x = 0; x <= size.width; x++) {
        final y =
            size.height / 2 +
            math.sin((x / size.width) * math.pi * waveCount + phase) *
                amplitude;
        if (x == 0) {
          path.moveTo(x, y);
        } else {
          path.lineTo(x, y);
        }
      }
    }

    canvas.drawPath(path, paint);
  }

  @override
  bool shouldRepaint(covariant _WavePainter oldDelegate) =>
      oldDelegate.isPowerOn != isPowerOn ||
      oldDelegate.frequency != frequency ||
      oldDelegate.phase != phase ||
      oldDelegate.audioLevel != audioLevel;
}
