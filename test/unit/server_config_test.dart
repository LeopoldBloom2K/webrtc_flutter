import 'package:flutter_test/flutter_test.dart';
import 'package:webrtc_flutter/server_config.dart';

void main() {
  test('시그널링 주소에서 같은 서버의 HTTP 주소를 만든다', () {
    expect(httpBaseOf('ws://192.168.0.3:8080'), 'http://192.168.0.3:8080');
    expect(httpBaseOf(' wss://example.com/?token=t '), 'https://example.com');
    expect(httpBaseOf('192.168.0.3:8080'), '');
  });
}
