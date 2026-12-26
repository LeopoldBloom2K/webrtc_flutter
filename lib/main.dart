import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import 'screens/call_main_screen.dart';

void main() {
  debugPrint('[APP] main() started — debug mode: $kDebugMode');
  runApp(const DeepVoiceApp());
}

// 앱 전체 다크 테마. 통화 화면(call_screen.dart)의 색과 같은 값.
const _kBg = Color(0xFF0F0F12);
const _kCard = Color(0xFF1A1A1F);
const _kCardBorder = Color(0xFF2A2A30);
const _kGreen = Color(0xFF34C759);

/// 앱 전체 테마. 화면 캡처 테스트(test_ui/)도 같은 테마를 쓴다.
ThemeData buildAppTheme() {
  final scheme = ColorScheme.fromSeed(
    seedColor: _kGreen,
    brightness: Brightness.dark,
  ).copyWith(
    primary: _kGreen,
    onPrimary: Colors.white,
    surface: _kCard,
  );
  return ThemeData(
    useMaterial3: true,
    colorScheme: scheme,
    scaffoldBackgroundColor: _kBg,
    appBarTheme: const AppBarTheme(
      backgroundColor: _kBg,
      foregroundColor: Colors.white,
      surfaceTintColor: Colors.transparent,
      scrolledUnderElevation: 0,
      elevation: 0,
    ),
    cardTheme: CardThemeData(
      color: _kCard,
      elevation: 0,
      margin: EdgeInsets.zero,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: const BorderSide(color: _kCardBorder),
      ),
    ),
    dialogTheme: const DialogThemeData(backgroundColor: _kCard),
  );
}

class DeepVoiceApp extends StatelessWidget {
  const DeepVoiceApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: '딥보이스 보안 통화',
      debugShowCheckedModeBanner: false,
      theme: buildAppTheme(),
      home: const CallMainScreen(),
    );
  }
}
