// 화면 점검용 캡처 — 기기 없이 상태별 화면을 PNG 로 남긴다.
//
//   flutter test --update-goldens test_ui/ui_snapshots_test.dart
//   → test_ui/shots/*.png
//
// test/ 밖에 두어서 평소 `flutter test` 에는 포함되지 않는다.
// 화면이 넘치면(RenderFlex overflowed) 해당 항목이 실패로 표시된다 = 레이아웃 문제.
// 글꼴: Mac 의 한글 글꼴을 찾아 쓰고, 못 찾으면 글자가 네모로 나온다(레이아웃 점검은 그대로 됨).

import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:webrtc_flutter/audio_relay.dart';
import 'package:webrtc_flutter/call_screen.dart';
import 'package:webrtc_flutter/main.dart';
import 'package:webrtc_flutter/screens/call_main_screen.dart';
import 'package:webrtc_flutter/webrtc_manager.dart' show AudioStats;

import '../test/mocks/mock_audio_relay.dart';
import '../test/mocks/mock_signaling_client.dart';
import '../test/mocks/mock_webrtc_manager.dart';

const _root = ValueKey('root');
final _nav = GlobalKey<NavigatorState>();
final List<MockAudioRelay> _relays = [];

Future<void> _loadFont(String family, List<String> paths) async {
  for (final p in paths) {
    final f = File(p);
    if (!f.existsSync()) continue;
    final loader = FontLoader(family)
      ..addFont(Future.value(ByteData.sublistView(f.readAsBytesSync())));
    await loader.load();
    return;
  }
}

Future<void> _loadFonts() async {
  const ko = [
    '/System/Library/Fonts/Supplemental/AppleGothic.ttf',
    '/Library/Fonts/Arial Unicode.ttf',
    '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
  ];
  await _loadFont('Roboto', ko);
  await _loadFont('monospace', ko);
  // Material 아이콘: flutter_tester 경로(…/bin/cache/artifacts/engine/…)에서 SDK 위치를 찾는다
  final exe = Platform.resolvedExecutable;
  final i = exe.indexOf('/bin/cache/');
  final root = Platform.environment['FLUTTER_ROOT'] ?? (i > 0 ? exe.substring(0, i) : null);
  if (root != null) {
    await _loadFont('MaterialIcons',
        ['$root/bin/cache/artifacts/material_fonts/MaterialIcons-Regular.otf']);
  }
}

/// iPhone 15 (393×852) 기본. SE 는 375×667, 상단 20.
void _device(WidgetTester t, {double w = 393, double h = 852, double top = 59, double bottom = 34}) {
  t.view.devicePixelRatio = 3;
  t.view.physicalSize = Size(w * 3, h * 3);
  t.view.padding = FakeViewPadding(top: top * 3, bottom: bottom * 3);
  t.view.viewPadding = FakeViewPadding(top: top * 3, bottom: bottom * 3);
  addTearDown(t.view.reset);
}

Future<void> _settle(WidgetTester t) async {
  await t.pump();
  await t.pump(const Duration(milliseconds: 400));
  await t.pump(const Duration(milliseconds: 400));
}

Future<void> _snap(String name) =>
    expectLater(find.byKey(_root), matchesGoldenFile('shots/$name.png'));

Future<void> _pumpApp(WidgetTester t) async {
  await t.pumpWidget(RepaintBoundary(
    key: _root,
    child: MaterialApp(
      navigatorKey: _nav,
      debugShowCheckedModeBanner: false,
      theme: buildAppTheme(),
      // 실제 앱의 첫 화면. 통화 화면은 그 위에 올려서 뒤로 가기 버튼까지 실제와 같게.
      home: const CallMainScreen(),
    ),
  ));
  await _settle(t);
}

Future<MockSignalingClient> _openCall(WidgetTester t,
    {bool connected = true, String name = '팀원 C'}) async {
  await _pumpApp(t);
  final sc = MockSignalingClient()..shouldConnectSucceed = connected;
  _nav.currentState!.push(MaterialPageRoute(
    builder: (_) => CallScreen(
      name: name,
      signalingClient: sc,
      webRTCManager: MockWebRTCManager(),
      initialServerUrl: connected ? 'ws://172.20.10.2:8080' : 'ws://10.0.2.2:8080',
      microphonePermissionChecker: () async => true,
      audioRelayFactory: (u, id, role) {
        final r = MockAudioRelay(u, id, role);
        _relays.add(r);
        return r;
      },
    ),
  ));
  await _settle(t);
  return sc;
}

Future<MockSignalingClient> _inCall(WidgetTester t, {String name = '팀원 C'}) async {
  final sc = await _openCall(t, name: name);
  await t.tap(find.text('발신'));
  await t.pump();
  sc.simulateIncomingMessage({'type': 'call_accept'});
  await t.pump(const Duration(milliseconds: 100));
  sc.simulateIncomingMessage({'type': 'session_start', 'session_id': 's1', 'role': 'caller'});
  await t.pump(const Duration(milliseconds: 100));
  await t.pump(const Duration(seconds: 1));
  return sc;
}

/// 확정(ai_detected)이 처음 오면 앱이 안내 창을 띄운다. keepAlert 가 false 면 '계속 통화'로 닫는다.
Future<void> _detect(WidgetTester t, String state, int? risk, double llr,
    {int chunks = 20, bool keepAlert = false}) async {
  _relays.last.simulateDetect(DetectStatus(
    speaker: 'callee',
    state: state,
    t: chunks.toDouble(),
    chunks: chunks,
    riskLevel: risk,
    llr: llr,
    isAi: state == 'ai_detected',
  ));
  await t.pump();
  if (state == 'ai_detected' && !keepAlert && find.text('계속 통화').evaluate().isNotEmpty) {
    await t.tap(find.text('계속 통화'));
    await _settle(t);
  }
}

Future<void> _openDev(WidgetTester t) async {
  await t.ensureVisible(find.text('개발자 정보'));
  await t.tap(find.text('개발자 정보'));
  await t.pump();
}

void main() {
  setUpAll(_loadFonts);
  setUp(_relays.clear);

  group('첫 화면', () {
    testWidgets('01 첫 화면', (t) async {
      _device(t);
      await _pumpApp(t);
      await _snap('01_main');
    });
    testWidgets('02 개발자 정보', (t) async {
      _device(t);
      await _pumpApp(t);
      await t.tap(find.byTooltip('개발자 정보'));
      await _settle(t);
      await _snap('02_dev_info_top');
      await t.drag(find.byType(ListView), const Offset(0, -2000));
      await _settle(t);
      await _snap('02_dev_info_bottom');
    });
    testWidgets('03 서버 설정 창', (t) async {
      _device(t);
      await _pumpApp(t);
      await t.tap(find.text('딥보이스 보호'));
      await _settle(t);
      await _snap('03_server_dialog');
    });
    testWidgets('04 연락처 삭제 창', (t) async {
      _device(t);
      await _pumpApp(t);
      await t.longPress(find.text('팀원 A'));
      await _settle(t);
      await _snap('04_delete_dialog');
    });
    testWidgets('05 긴 이름 연락처 추가', (t) async {
      _device(t);
      await _pumpApp(t);
      await t.enterText(find.byType(TextField), '아주아주긴이름을가진연락처테스트사용자입니다');
      await t.tap(find.byTooltip('연락처 추가'));
      await _settle(t);
      await _snap('05_long_name');
    });
    testWidgets('06 첫 화면 iPhone SE', (t) async {
      _device(t, w: 375, h: 667, top: 20, bottom: 0);
      await _pumpApp(t);
      await _snap('06_main_se');
    });
  });

  group('통화 화면', () {
    testWidgets('10 서버 연결 전', (t) async {
      _device(t);
      await _openCall(t, connected: false);
      await _snap('10_call_disconnected');
    });
    testWidgets('11 통화 화면에서는 주소를 고칠 수 없음', (t) async {
      _device(t);
      await _openCall(t, connected: false);
      expect(find.byType(TextField), findsNothing);
      expect(find.text('주소는 첫 화면에서 바꿀 수 있습니다.'), findsOneWidget);
    });
    testWidgets('12 대기 (연결됨)', (t) async {
      _device(t);
      await _openCall(t);
      await _snap('12_call_idle');
    });
    testWidgets('13 발신 중', (t) async {
      _device(t);
      await _openCall(t);
      await t.tap(find.text('발신'));
      await t.pump(const Duration(milliseconds: 300));
      await _snap('13_call_calling');
    });
    testWidgets('14 전화 옴', (t) async {
      _device(t);
      final sc = await _openCall(t);
      sc.simulateIncomingMessage({'type': 'call_request'});
      await t.pump(const Duration(milliseconds: 300));
      await _snap('14_call_incoming');
    });
    testWidgets('15 통화 중 분석', (t) async {
      _device(t);
      await _inCall(t);
      await _snap('15_incall_analyzing');
    });
    testWidgets('16 통화 중 사람', (t) async {
      _device(t);
      await _inCall(t);
      await _detect(t, 'human', 2, -3.1);
      await _snap('16_incall_human');
    });
    testWidgets('17 통화 중 의심', (t) async {
      _device(t);
      await _inCall(t);
      await _detect(t, 'ai_suspected', 6, 0.8);
      await _snap('17_incall_suspected');
    });
    testWidgets('18 통화 중 확정', (t) async {
      _device(t);
      await _inCall(t);
      await _detect(t, 'ai_detected', 9, 2.4);
      await _snap('18_incall_detected');
    });
    testWidgets('18a 확정 순간 안내 창', (t) async {
      _device(t);
      await _inCall(t);
      await _detect(t, 'ai_detected', 9, 2.4, keepAlert: true);
      await _settle(t);
      await _snap('18a_incall_alert');
    });
    testWidgets('18d 확정 뒤 탐지 끄기', (t) async {
      _device(t);
      await _inCall(t);
      await _detect(t, 'ai_detected', 9, 2.4);
      await t.tap(find.byType(Switch));
      await _settle(t);
      expect(find.text('AI 탐지 꺼짐'), findsOneWidget);
      await _snap('18d_incall_detect_off');
      await _detect(t, 'ai_detected', 9, 2.4, chunks: 30);
      expect(find.text('AI 음성으로 확정되었습니다'), findsNothing);
      await t.tap(find.byType(Switch));
      await _settle(t);
      expect(find.text('AI 음성 확정 · 보이스피싱 주의'), findsOneWidget);
    });
    testWidgets('18e 탐지를 끈 동안 확정되면 안내 창 없음', (t) async {
      _device(t);
      await _inCall(t);
      await _detect(t, 'ai_suspected', 6, 0.8);
      await t.tap(find.byType(Switch));
      await _settle(t);
      await _detect(t, 'ai_detected', 9, 2.4, keepAlert: true);
      expect(find.text('AI 음성으로 확정되었습니다'), findsNothing);
    });
    testWidgets('18b 확정 뒤 위험도가 내려가도 최고값 유지', (t) async {
      _device(t);
      await _inCall(t);
      await _detect(t, 'ai_detected', 9, 2.4);
      await _detect(t, 'ai_detected', 2, -3.0, chunks: 40);
      await _snap('18b_incall_detected_risk_drop');
    });
    testWidgets('18c 판단 방법 설명', (t) async {
      _device(t);
      await _inCall(t);
      await _detect(t, 'ai_suspected', 6, 0.8);
      await t.tap(find.byTooltip('판단 방법 설명'));
      await _settle(t);
      await _snap('18c_help_sheet');
    });
    testWidgets('19 확정 + 개발자 정보 + 음소거', (t) async {
      _device(t);
      await _inCall(t);
      await _detect(t, 'ai_detected', 9, 2.4);
      _relays.last.simulateStats(const AudioStats(
        micLevel: 0.05,
        sentDelta: 10,
        receivedDelta: 10,
        bytesReceivedDelta: 32000,
        speakerActive: true,
        isStalled: false,
      ));
      await t.pump();
      await t.tap(find.text('음소거'));
      await t.pump();
      await _openDev(t);
      await _snap('19_incall_dev_muted');
    });
    testWidgets('20 출력 경로 선택 (AirPods 연결)', (t) async {
      _device(t);
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger.setMockMethodCallHandler(
        const MethodChannel('voiceguard/audio_route'),
        (call) async => call.method == 'routes'
            ? {
                'current': 'speaker',
                'options': [
                  {'id': 'receiver', 'name': 'iPhone', 'type': 'receiver'},
                  {'id': 'speaker', 'name': '스피커', 'type': 'speaker'},
                  {'id': 'bt1', 'name': 'AirPods Pro', 'type': 'bluetooth'},
                ],
              }
            : null,
      );
      addTearDown(() => TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(const MethodChannel('voiceguard/audio_route'), null));
      await _inCall(t);
      await t.tap(find.text('스피커'));
      await _settle(t);
      await _snap('20_route_sheet');
    });
    testWidgets('21 확정 iPhone SE', (t) async {
      _device(t, w: 375, h: 667, top: 20, bottom: 0);
      await _inCall(t);
      await _detect(t, 'ai_detected', 9, 2.4);
      await _snap('21_incall_detected_se');
    });
    testWidgets('22 긴 이름 + 글자 크게(130%)', (t) async {
      _device(t);
      t.platformDispatcher.textScaleFactorTestValue = 1.3;
      addTearDown(t.platformDispatcher.clearTextScaleFactorTestValue);
      await _inCall(t, name: '아주아주긴이름을가진연락처테스트사용자입니다');
      await _detect(t, 'ai_detected', 9, 2.4);
      await _snap('22_incall_large_text');
    });
  });
}
