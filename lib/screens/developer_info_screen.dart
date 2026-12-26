import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../server_config.dart';

/// 첫 화면 톱니바퀴 → 개발자 정보.
/// 앱 빌드 설정과 서버 연결·음성 형식·판정 규칙을 한눈에 확인하는 읽기 전용 화면.
/// 서버 주소 변경은 첫 화면의 '딥보이스 보호' 카드에서 한다.
class DeveloperInfoScreen extends StatelessWidget {
  const DeveloperInfoScreen({super.key, required this.serverUrl});

  final String serverUrl;

  // lib/audio_relay.dart 의 _kEchoCancel 과 같은 값 (빌드 때 --dart-define 으로 정해짐)
  static const bool _echoCancel =
      bool.fromEnvironment('VG_ECHO_CANCEL', defaultValue: true);

  static String get _buildMode => kReleaseMode
      ? 'Release'
      : kProfileMode
          ? 'Profile'
          : 'Debug';

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        centerTitle: true,
        title: const Text(
          '개발자 정보',
          style: TextStyle(fontSize: 17, fontWeight: FontWeight.w600),
        ),
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 24),
          children: [
            _section('앱', [
              _row(Icons.build_outlined, '빌드 모드', _buildMode),
              _row(Icons.phone_iphone, '플랫폼', defaultTargetPlatform.name),
              _row(
                Icons.graphic_eq,
                'iOS 음성 처리 (echoCancel)',
                _echoCancel ? '켬' : '끔',
                note: _echoCancel
                    ? '탐지 오탐이 늘 수 있음. --dart-define=VG_ECHO_CANCEL=false 로 빌드'
                    : null,
              ),
            ]),
            _section('연결', [
              _row(Icons.dns_outlined, '시그널링 서버', serverUrl,
                  note: '변경은 첫 화면의 딥보이스 보호 카드에서'),
              _row(Icons.call_split, '통화 음성 채널', '$serverUrl/audio'),
              _row(Icons.shield_outlined, 'VocalCrypt 단독 시험 서버',
                  httpBaseOf(serverUrl),
                  note: '통화 화면 개발자 정보의 단독 시험 전용'),
            ]),
            _section('음성 형식', [
              _row(Icons.mic_none, '마이크 → 서버', 'PCM16 · 16 kHz · 모노'),
              _row(Icons.timer_outlined, '전송 단위', '100 ms 프레임'),
              _row(Icons.tune, 'VocalCrypt 목표 SNR', '22 dB'),
            ]),
            _section('AI 음성 판정 (서버 기본값)', [
              _row(Icons.memory, '탐지 모델', 'XLS-R 300M + AASIST'),
              _row(Icons.timelapse, '판정 단위', '발화 1초마다'),
              _row(Icons.warning_amber_outlined, '의심', '최근 5초 평균 LLR > 0'),
              _row(Icons.gpp_bad_outlined, '확정', '최근 15초 평균 LLR > 0 (되돌리지 않음)'),
            ]),
          ],
        ),
      ),
    );
  }

  static Widget _section(String title, List<Widget> rows) {
    return Padding(
      padding: const EdgeInsets.only(top: 16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(4, 0, 4, 8),
            child: Text(
              title,
              style: const TextStyle(
                fontSize: 13,
                fontWeight: FontWeight.w600,
                color: Color(0xFF8E8E93),
              ),
            ),
          ),
          Card(
            clipBehavior: Clip.antiAlias,
            child: Column(
              children: [
                for (var i = 0; i < rows.length; i++) ...[
                  if (i > 0)
                    const Divider(height: 1, indent: 56, color: Color(0xFF2A2A30)),
                  rows[i],
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }

  static Widget _row(IconData icon, String label, String value, {String? note}) {
    return ListTile(
      leading: Icon(icon, color: const Color(0xFF8E8E93)),
      title: Text(label, style: const TextStyle(fontSize: 14)),
      subtitle: Text(
        note == null ? value : '$value\n$note',
        style: const TextStyle(fontSize: 13, color: Color(0xFFB0B0B8), height: 1.4),
      ),
      isThreeLine: note != null,
    );
  }
}
