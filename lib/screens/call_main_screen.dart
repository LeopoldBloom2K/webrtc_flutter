import 'package:flutter/material.dart';

import '../call_screen.dart';
import '../models/contact.dart';
import '../server_config.dart';
import '../widgets/profile_circle.dart';
import '../widgets/status_circle.dart';
import 'developer_info_screen.dart';

class CallMainScreen extends StatefulWidget {
  const CallMainScreen({super.key});

  @override
  State<CallMainScreen> createState() => _CallMainScreenState();
}

class _CallMainScreenState extends State<CallMainScreen> {
  final TextEditingController _nameController = TextEditingController();
  String _serverUrl = kDefaultServerUrl;

  final List<Contact> _contacts = [
    Contact(name: '팀원 A'),
    Contact(name: '팀원 B'),
    Contact(name: '팀원 C'),
  ];

  void _addContact() {
    final name = _nameController.text.trim();
    if (name.isEmpty) return;
    setState(() {
      _contacts.add(Contact(name: name));
      _nameController.clear();
    });
  }

  void _deleteContact(int index) {
    showDialog(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('연락처 삭제'),
        content: Text('${_contacts[index].name}을(를) 삭제할까요?'),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('취소'),
          ),
          TextButton(
            style: TextButton.styleFrom(
              foregroundColor: Theme.of(ctx).colorScheme.error,
            ),
            onPressed: () {
              setState(() => _contacts.removeAt(index));
              Navigator.pop(ctx);
            },
            child: const Text('삭제'),
          ),
        ],
      ),
    );
  }

  void _showServerSettings() {
    final controller = TextEditingController(text: _serverUrl);
    showDialog(
      context: context,
      builder: (ctx) => AlertDialog(
        icon: const Icon(Icons.dns_outlined),
        title: const Text('서버 설정'),
        content: TextField(
          controller: controller,
          keyboardType: TextInputType.url,
          autocorrect: false,
          decoration: const InputDecoration(
            labelText: '시그널링 서버 URL',
            hintText: 'ws://10.0.2.2:8080',
            border: OutlineInputBorder(),
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('취소'),
          ),
          FilledButton(
            onPressed: () {
              setState(() => _serverUrl = controller.text.trim());
              Navigator.pop(ctx);
            },
            child: const Text('저장'),
          ),
        ],
      ),
    );
  }

  @override
  void dispose() {
    _nameController.dispose();
    super.dispose();
  }

  void _openCall(Contact contact) {
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => CallScreen(
          name: contact.name,
          initialServerUrl: _serverUrl,
          onServerUrlChanged: (url) {
            if (mounted) setState(() => _serverUrl = url);
          },
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    const sub = Color(0xFF8E8E93);
    return Scaffold(
      appBar: AppBar(
        centerTitle: true,
        title: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(Icons.shield, size: 20, color: scheme.primary),
            const SizedBox(width: 8),
            const Text(
              '딥보이스 보안 통화',
              style: TextStyle(fontSize: 17, fontWeight: FontWeight.w600),
            ),
          ],
        ),
        actions: [
          IconButton(
            icon: const Icon(Icons.settings_outlined),
            onPressed: () => Navigator.push(
              context,
              MaterialPageRoute(
                builder: (_) => DeveloperInfoScreen(serverUrl: _serverUrl),
              ),
            ),
            tooltip: '개발자 정보',
          ),
        ],
      ),
      body: SafeArea(
        child: Column(
          children: [
            Expanded(
              child: ListView(
                padding: const EdgeInsets.fromLTRB(16, 8, 16, 16),
                children: [
                  // ── 보호 상태 + 연결 서버 ──────────────────────
                  Card(
                    clipBehavior: Clip.antiAlias,
                    child: ListTile(
                      contentPadding: const EdgeInsets.fromLTRB(16, 8, 12, 8),
                      leading: CircleAvatar(
                        backgroundColor: scheme.primary.withValues(alpha: 0.15),
                        child: Icon(Icons.verified_user, color: scheme.primary),
                      ),
                      title: const Text(
                        '딥보이스 보호',
                        style: TextStyle(fontWeight: FontWeight.w600),
                      ),
                      subtitle: Text(
                        'AI 음성 탐지 · 음성 보호\n서버 $_serverUrl',
                        style: const TextStyle(color: sub, height: 1.4),
                      ),
                      isThreeLine: true,
                      trailing: const Icon(Icons.chevron_right, color: sub),
                      onTap: _showServerSettings,
                    ),
                  ),
                  const SizedBox(height: 24),
                  // ── 연락처 ────────────────────────────────────
                  const Padding(
                    padding: EdgeInsets.symmetric(horizontal: 4),
                    child: Text(
                      '연락처',
                      style: TextStyle(
                        fontSize: 13,
                        fontWeight: FontWeight.w600,
                        color: sub,
                      ),
                    ),
                  ),
                  const SizedBox(height: 8),
                  if (_contacts.isEmpty)
                    const Padding(
                      padding: EdgeInsets.symmetric(vertical: 32),
                      child: Center(
                        child: Text('아래에서 연락처를 추가하세요',
                            style: TextStyle(color: sub)),
                      ),
                    )
                  else
                    Card(
                      clipBehavior: Clip.antiAlias,
                      child: Column(
                        children: [
                          for (var i = 0; i < _contacts.length; i++) ...[
                            if (i > 0)
                              const Divider(
                                height: 1,
                                indent: 76,
                                color: Color(0xFF2A2A30),
                              ),
                            _ContactTile(
                              name: _contacts[i].name,
                              isOn: _contacts[i].isOn,
                              onTap: () => _openCall(_contacts[i]),
                              onLongPress: () => _deleteContact(i),
                            ),
                          ],
                        ],
                      ),
                    ),
                  const SizedBox(height: 10),
                  const Padding(
                    padding: EdgeInsets.symmetric(horizontal: 4),
                    child: Text(
                      '길게 누르면 삭제할 수 있습니다',
                      style: TextStyle(fontSize: 12, color: sub),
                    ),
                  ),
                ],
              ),
            ),
            // ── 연락처 추가 ───────────────────────────────────
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 16),
              child: Row(
                children: [
                  Expanded(
                    child: TextField(
                      controller: _nameController,
                      onSubmitted: (_) => _addContact(),
                      textInputAction: TextInputAction.done,
                      decoration: InputDecoration(
                        hintText: '이름 입력',
                        prefixIcon: const Icon(Icons.person_add_alt),
                        filled: true,
                        fillColor: const Color(0xFF1A1A1F),
                        contentPadding: const EdgeInsets.symmetric(vertical: 14),
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(28),
                          borderSide: BorderSide.none,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 12),
                  IconButton.filled(
                    onPressed: _addContact,
                    icon: const Icon(Icons.add),
                    tooltip: '연락처 추가',
                    style: IconButton.styleFrom(minimumSize: const Size(52, 52)),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _ContactTile extends StatelessWidget {
  final String name;
  final bool isOn;
  final VoidCallback onTap;
  final VoidCallback onLongPress;

  const _ContactTile({
    required this.name,
    required this.isOn,
    required this.onTap,
    required this.onLongPress,
  });

  @override
  Widget build(BuildContext context) {
    return ListTile(
      contentPadding: const EdgeInsets.fromLTRB(16, 6, 12, 6),
      leading: const ProfileCircle(),
      title: Text(
        name,
        style: const TextStyle(fontSize: 17, fontWeight: FontWeight.w500),
      ),
      trailing: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          StatusCircle(isOn: isOn),
          const SizedBox(width: 12),
          IconButton.filledTonal(
            onPressed: onTap,
            icon: const Icon(Icons.call),
            tooltip: '전화 걸기',
          ),
        ],
      ),
      onTap: onTap,
      onLongPress: onLongPress,
    );
  }
}
