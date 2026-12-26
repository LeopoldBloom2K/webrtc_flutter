import 'package:flutter/material.dart';

class ProfileCircle extends StatelessWidget {
  const ProfileCircle({super.key});

  @override
  Widget build(BuildContext context) {
    return const CircleAvatar(
      radius: 24,
      backgroundColor: Color(0xFF2C2C32),
      child: Icon(Icons.person_outline, size: 26, color: Colors.white),
    );
  }
}
