// lib/audio_route.dart
//
// 통화 음성 출력 경로: 수화부(귀에 대는 쪽) / 스피커 / 블루투스·유선 기기.
// iOS 는 ios/Runner/AppDelegate.swift 의 'voiceguard/audio_route' 채널이 처리한다.
// AVAudioSession 의 모드는 건드리지 않는다(모드를 바꾸면 마이크 처리 경로가 달라져
// 탐지 점수가 움직일 수 있음). 안드로이드는 아직 없음 → routes() 는 null, setRoute() 는 false.

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

/// 고를 수 있는 출력 경로 하나. id 는 'receiver' | 'speaker' | 기기 uid.
class AudioRouteOption {
  const AudioRouteOption({required this.id, required this.name, required this.type});
  final String id;
  final String name;

  /// receiver | speaker | bluetooth | wired
  final String type;
}

class AudioRoutes {
  const AudioRoutes({required this.current, required this.options});
  final String current;
  final List<AudioRouteOption> options;

  /// 수화부·스피커 말고 고를 기기(블루투스·유선)가 있는지
  bool get hasExternal => options.any((o) => o.type == 'bluetooth' || o.type == 'wired');
}

class AudioRoute {
  static const _channel = MethodChannel('voiceguard/audio_route');

  /// 지금 경로와 고를 수 있는 경로. 못 읽으면 null.
  static Future<AudioRoutes?> routes() async {
    try {
      final m = await _channel.invokeMapMethod<String, dynamic>('routes');
      if (m == null) return null;
      final opts = (m['options'] as List? ?? const [])
          .map((e) => Map<String, dynamic>.from(e as Map))
          .map((e) => AudioRouteOption(
                id: e['id'] as String,
                name: e['name'] as String,
                type: e['type'] as String,
              ))
          .toList();
      return AudioRoutes(current: m['current'] as String? ?? 'speaker', options: opts);
    } catch (e) {
      debugPrint('[AudioRoute] 경로 목록 실패: $e');
      return null;
    }
  }

  /// 통화 중 화면 자동 잠금을 끄고(true) 켠다(false). 실패해도 통화에는 영향 없음.
  static Future<void> keepAwake(bool on) async {
    try {
      await _channel.invokeMethod<void>('keepAwake', {'on': on});
    } catch (e) {
      debugPrint('[AudioRoute] 화면 잠금 설정 실패: $e');
    }
  }

  /// [id] 경로로 바꾼다. 바꿨으면 true.
  static Future<bool> setRoute(String id) async {
    try {
      await _channel.invokeMethod<void>('setRoute', {'id': id});
      return true;
    } catch (e) {
      debugPrint('[AudioRoute] 출력 경로 변경 실패: $e');
      return false;
    }
  }
}
