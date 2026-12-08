import 'dart:io';

import 'package:test/test.dart';

void main() {
  test(
    'wisdom and planner threads (test/process_wide/wisdom_threads.dart)',
    () async {
      // See test/process_wide/wisdom_threads.dart for why these tests run in
      // a process of their own.
      final result = await Process.run(Platform.resolvedExecutable, [
        'run',
        'test/process_wide/wisdom_threads.dart',
      ]);
      expect(
        result.exitCode,
        0,
        reason: 'stdout:\n${result.stdout}\nstderr:\n${result.stderr}',
      );
    },
    timeout: const Timeout(Duration(minutes: 5)),
  );
}
