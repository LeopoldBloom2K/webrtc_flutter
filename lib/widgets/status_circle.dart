import 'package:flutter/material.dart';

class StatusCircle extends StatelessWidget {
  final bool isOn;

  const StatusCircle({
    super.key,
    required this.isOn,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      width: 12,
      height: 12,
      decoration: BoxDecoration(
        color: isOn ? const Color(0xFF34C759) : const Color(0xFF3A3A40),
        shape: BoxShape.circle,
      ),
    );
  }
}
