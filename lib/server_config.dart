/// 앱이 처음에 쓰는 서버 주소. 첫 화면에서 바꿀 수 있다.
/// 실기기: flutter run --dart-define=VG_SERVER=ws://<서버 IP>:8080
/// 기본값은 Android 에뮬레이터에서 본 PC 주소.
const String kDefaultServerUrl =
    String.fromEnvironment('VG_SERVER', defaultValue: 'ws://10.0.2.2:8080');

/// 시그널링 주소(ws/wss)와 같은 서버의 HTTP 주소. 주소가 잘못됐으면 빈 문자열.
String httpBaseOf(String wsUrl) {
  final uri = Uri.tryParse(wsUrl.trim());
  if (uri == null || uri.host.isEmpty) return '';
  return '${uri.scheme == 'wss' ? 'https' : 'http'}://${uri.authority}';
}
