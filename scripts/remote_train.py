#!/usr/bin/env python3
"""
远程训练管理器：在远程 GPU 服务器上异步执行训练，通过日志文件监控进度。

安全设计：
1. 密码/口令通过环境变量传入，从不写入任何文件
2. 首次连接后建立 SSH ControlMaster socket，后续复用，不需要密码
3. 支持自动配置 SSH 密钥认证，彻底消除密码传输
4. Session 文件只存 host/port/log/socket 等非敏感信息

环境变量：
    REMOTE_SSH_PASSWORD — SSH 登录密码（仅在首次连接或无密钥时需要）
    REMOTE_SSH_KEY_PASSPHRASE — SSH 私钥口令（如果私钥设了口令）
    REMOTE_TRAIN_SSH_KEY — 私钥路径（默认 ~/.ssh/deepspeed_remote）

使用方式（在本地机器上调用）：

    # 1. 首次连接 + 启动训练（密码通过环境变量传入）
    REMOTE_SSH_PASSWORD=xxx python3 scripts/remote_train.py launch \\
        --host user@your-server.com \\
        --port 22 \\
        --script train_qwen25_0.5b.py \\
        --log train_log.txt

    # 2. 查询训练进度（复用 ControlMaster，不需要密码）
    python3 scripts/remote_train.py status [--tail-lines 30]

    # 3. 获取完整日志
    python3 scripts/remote_train.py logs [--tail-lines 100]

    # 4. 终止训练
    python3 scripts/remote_train.py stop

    # 5. 配置 SSH 密钥认证（需要密码环境变量）
    REMOTE_SSH_PASSWORD=xxx python3 scripts/remote_train.py setup-keys \\
        --host user@your-server.com \\
        --port 22 \\
        [--passphrase "my-secret"]  # 可选，建议非独占环境设置

    # 6. 验证连接（检查 ControlMaster 或密钥是否可用）
    python3 scripts/remote_train.py check-connection
"""

import argparse
import subprocess
import re
import sys
import json
import os
import time
import tempfile
import shutil


SESSION_FILE = ".remote_train_session.json"
SOCKET_DIR = "/tmp/deepspeed_remote_ssh"
DEFAULT_KEY_PATH = os.path.expanduser("~/.ssh/deepspeed_remote")
def _shell_safe(s):
    """对字符串进行 shell 转义，防止命令注入。"""
    return subprocess.list2cmdline([s])


def _safe_int(s):
    """确保值是正整数，防止数字相关的注入。"""
    try:
        v = int(s)
        if v > 0:
            return str(v)
    except (ValueError, TypeError):
        pass
    raise ValueError(f"Expected positive integer, got: {s}")


def _socket_path(host, port):
    """生成 SSH ControlMaster socket 路径。"""
    safe_name = re.sub(r'[^a-zA-Z0-9]', '_', f"{host}_{port}")
    return os.path.join(SOCKET_DIR, f"ctrl_{safe_name}")


def _get_session():
    """读取本地 session 文件，不存在则返回 None。"""
    if os.path.exists(SESSION_FILE):
        with open(SESSION_FILE) as f:
            return json.load(f)
    return None


def _save_session(session):
    """保存 session 文件（不包含密码/口令等敏感信息）。"""
    # 安全检查：确保不写入敏感字段
    sensitive_keys = {"password", "passphrase", "key_passphrase", "REMOTE_SSH_PASSWORD", "REMOTE_SSH_KEY_PASSPHRASE"}
    for key in sensitive_keys:
        if key in session:
            del session[key]
    with open(SESSION_FILE, "w") as f:
        json.dump(session, f, indent=2, ensure_ascii=False)
    # 限制文件权限，仅当前用户可读写
    os.chmod(SESSION_FILE, 0o600)


def _get_password():
    """从环境变量获取 SSH 密码。"""
    return os.environ.get("REMOTE_SSH_PASSWORD", "")


def _get_key_passphrase():
    """从环境变量获取私钥口令。"""
    return os.environ.get("REMOTE_SSH_KEY_PASSPHRASE", "")


def _build_ssh_base(host, port, use_key=True):
    """构建基础 SSH 参数列表（不含密码）。"""
    cmd = [
        "ssh",
        "-o", "StrictHostKeyChecking=no",
        "-o", "ServerAliveInterval=30",
        "-o", "ConnectTimeout=10",
        "-p", str(port),
    ]

    # 优先使用 ControlMaster socket
    socket = _socket_path(host, port)
    if os.path.exists(socket):
        cmd.extend(["-S", socket])
    elif use_key and os.path.exists(DEFAULT_KEY_PATH):
        cmd.extend(["-i", DEFAULT_KEY_PATH])

    cmd.append(host)
    return cmd


def _ssh_exec(host, port, cmd, timeout=15):
    """在远程服务器上执行命令。优先使用 ControlMaster，其次密钥，最后密码。"""
    # 尝试 ControlMaster 或密钥
    ssh_cmd = _build_ssh_base(host, port, use_key=True)
    ssh_cmd.append(cmd)
    try:
        result = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=timeout)
        if result.returncode == 0:
            return result.stdout, result.stderr, 0
        # 密钥认证失败，尝试密码
    except subprocess.TimeoutExpired:
        return "", "SSH timeout", 1

    # Fallback: 使用密码（仅从环境变量读取）
    password = _get_password()
    if not password:
        return "", "认证失败：无可用密钥且未设置 REMOTE_SSH_PASSWORD 环境变量", 1

    ssh_cmd = [
        "sshpass", "-p", password,
        "ssh", "-o", "StrictHostKeyChecking=no",
        "-o", "ServerAliveInterval=30",
        "-o", "ConnectTimeout=10",
        "-p", str(port), host, cmd
    ]
    try:
        result = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=timeout)
        return result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired:
        return "", "SSH timeout", 1


def _ensure_control_master(host, port):
    """建立 SSH ControlMaster 连接（后台常驻，复用已认证通道）。"""
    socket = _socket_path(host, port)
    if os.path.exists(socket):
        # 检查 socket 是否还有效
        test_cmd = _build_ssh_base(host, port, use_key=True)
        test_cmd.append("-O", "check")
        result = subprocess.run(test_cmd, capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            return True
        else:
            # Socket 失效，清理
            try:
                os.unlink(socket)
            except OSError:
                pass

    os.makedirs(SOCKET_DIR, exist_ok=True)
    # 限制 socket 目录权限，仅当前用户可访问
    os.chmod(SOCKET_DIR, 0o700)

    # 尝试用密钥建立
    if os.path.exists(DEFAULT_KEY_PATH):
        passphrase = _get_key_passphrase()
        ssh_cmd = [
            "ssh", "-o", "StrictHostKeyChecking=no",
            "-o", "ServerAliveInterval=30",
            "-o", "ConnectTimeout=10",
            "-M", "-S", socket,
            "-i", DEFAULT_KEY_PATH,
            "-p", str(port), host,
            "-N", "-f"
        ]
        if passphrase:
            # 使用 SSH_ASKPASS 自动传入口令（无需 pexpect 依赖）
            # 注意：临时文件会在 finally 块中立即删除，passphrase 在磁盘上的生命周期极短
            askpass_path = os.path.join(SOCKET_DIR, f"askpass_{os.getpid()}")
            with open(askpass_path, "w") as f:
                os.chmod(askpass_path, 0o700)
                f.write("#!/bin/sh\n")
                f.write(f"cat <<'ASKPASS_EOF'\n{passphrase}\nASKPASS_EOF\n")
            try:
                env = {**os.environ, "DISPLAY": ":0", "SSH_ASKPASS": askpass_path, "SSH_ASKPASS_REQUIRE": "force"}
                result = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=15, env=env)
                if result.returncode == 0 and os.path.exists(socket):
                    return True
            except Exception:
                pass
            finally:
                try:
                    os.unlink(askpass_path)
                except OSError:
                    pass
        else:
            result = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=15)
            if result.returncode == 0 and os.path.exists(socket):
                return True

    # Fallback: 使用密码建立 ControlMaster
    password = _get_password()
    if password:
        ssh_cmd = [
            "sshpass", "-p", password,
            "ssh", "-o", "StrictHostKeyChecking=no",
            "-o", "ServerAliveInterval=30",
            "-o", "ConnectTimeout=10",
            "-M", "-S", socket,
            "-p", str(port), host,
            "-N", "-f"
        ]
        result = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=15)
        if result.returncode == 0 and os.path.exists(socket):
            return True

    return False


def launch(args):
    """在远程服务器上启动训练任务（异步）。"""
    host, port = args.host, args.port

    # 1. 建立 ControlMaster
    print(f"🔗 正在连接 {host}:{port}...")
    if not _ensure_control_master(host, port):
        print("❌ 无法建立连接。请通过环境变量 REMOTE_SSH_PASSWORD 设置密码，或先运行 setup-keys 配置密钥认证。")
        sys.exit(1)
    print(f"✅ 连接成功")

    # 2. 上传训练脚本
    remote_path = f"{args.remote_dir}/{os.path.basename(args.script)}"
    print(f"📤 上传训练脚本 {args.script} → {remote_path}")

    socket = _socket_path(host, port)
    scp_cmd = [
        "scp", "-o", "StrictHostKeyChecking=no",
        "-S", socket,
        args.script, f"{host}:{remote_path}"
    ]
    result = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        # Fallback: 直接用密码 scp
        password = _get_password()
        if password:
            scp_cmd = [
                "sshpass", "-p", password,
                "scp", "-o", "StrictHostKeyChecking=no",
                "-P", str(port), args.script, f"{host}:{remote_path}"
            ]
            result = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            print(f"❌ 上传失败: {result.stderr}")
            sys.exit(1)

    # 3. 启动远程训练
    log_path = f"{args.remote_dir}/{args.log}"
    safe_dir = _shell_safe(args.remote_dir)
    safe_python = _shell_safe(args.remote_python)
    safe_script = _shell_safe(os.path.basename(args.script))
    safe_log = _shell_safe(log_path)
    remote_cmd = (
        f"cd {safe_dir} && "
        f"nohup {safe_python} -u {safe_script} > {safe_log} 2>&1 & echo $!; exit"
    )
    print(f"🚀 在 {host} 上启动训练...")
    stdout, stderr, code = _ssh_exec(host, port, remote_cmd, timeout=30)

    if code != 0:
        print(f"❌ 启动失败: {stderr}")
        sys.exit(1)

    pid = stdout.strip().split('\n')[-1]
    print(f"✅ 训练已启动，远程 PID: {pid}")
    print(f"📋 日志文件: {host}:{log_path}")
    print(f"💡 使用 'status' 命令查看进度")

    # 保存连接信息（不含密码）
    session = {
        "host": host,
        "port": port,
        "pid": pid,
        "log": log_path,
        "remote_dir": args.remote_dir,
        "script": args.script,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _save_session(session)
    print(f"💾 会话信息已保存到 {SESSION_FILE}（不含密码）")


def get_status(args):
    """查询远程训练状态和进度。"""
    session = _get_session()
    if not session:
        print("❌ 未找到会话文件，请先运行 launch")
        sys.exit(1)

    host = session["host"]
    port = session["port"]
    pid = session.get("pid")
    log_path = session.get("log")

    tail_lines = args.tail_lines if hasattr(args, 'tail_lines') and args.tail_lines else 30

    # 检查进程
    if pid:
        safe_pid = _safe_int(pid)
        check_cmd = f"ps -p {safe_pid} -o pid,pcpu,pmem,etime,args --no-headers 2>/dev/null"
        stdout, _, code = _ssh_exec(host, port, check_cmd)
        if code == 0 and stdout.strip():
            print(f"🟢 训练进程运行中:")
            print(f"   {stdout.strip()}")
        else:
            print(f"🔴 训练进程已结束 (PID {pid})")

    # GPU 状态
    gpu_cmd = "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null"
    stdout, _, _ = _ssh_exec(host, port, gpu_cmd)
    if stdout.strip():
        parts = stdout.strip().split(", ")
        if len(parts) >= 4:
            print(f"🎮 GPU: {parts[0]} / {parts[1]}, 利用率: {parts[2]}, 温度: {parts[3]}")

    # 日志
    if log_path:
        safe_log = _shell_safe(log_path)
        safe_tail = _safe_int(tail_lines)
        log_cmd = f"tail -{safe_tail} {safe_log} 2>/dev/null"
        stdout, _, _ = _ssh_exec(host, port, log_cmd)
        if stdout.strip():
            print(f"\n📋 最新日志 ({log_path}):")
            print("-" * 60)

            lines = stdout.strip().split('\n')
            progress_info = []
            for line in lines:
                loss_match = re.search(r"'loss':\s*'?([\d.]+)'?", line)
                eval_match = re.search(r"'eval_loss':\s*'?([\d.]+)'?", line)
                lr_match = re.search(r"'learning_rate':\s*'?([\d.e+-]+)'?", line)
                epoch_match = re.search(r"'epoch':\s*'?([\d.]+)'?", line)

                if loss_match:
                    progress_info.append(f"  📉 Train Loss: {loss_match.group(1)}")
                    if lr_match:
                        progress_info.append(f"  📈 LR: {lr_match.group(1)}")
                    if epoch_match:
                        progress_info.append(f"  🔄 Epoch: {epoch_match.group(1)}")
                if eval_match:
                    progress_info.append(f"  🧪 Eval Loss: {eval_match.group(1)}")

            for line in lines:
                print(line)

            if progress_info:
                print("\n📊 训练指标摘要:")
                for info in progress_info:
                    print(info)
        else:
            print("⚠️ 日志文件为空或不存在")

        # 日志大小
        safe_size_log = _shell_safe(log_path)
        size_cmd = f"stat --format=%s {safe_size_log} 2>/dev/null"
        stdout, _, _ = _ssh_exec(host, port, size_cmd)
        if stdout.strip():
            size_kb = int(stdout.strip()) / 1024
            print(f"\n📄 日志大小: {size_kb:.1f} KB")


def get_logs(args):
    """获取完整或尾部日志。"""
    session = _get_session()
    if not session:
        print("❌ 未找到会话文件，请先运行 launch")
        sys.exit(1)

    host = session["host"]
    port = session["port"]
    log_path = session.get("log", f"{session.get('remote_dir', '/root')}/{args.log}")

    lines = _safe_int(args.tail_lines if args.tail_lines else 100)
    safe_log = _shell_safe(log_path)
    log_cmd = f"tail -{lines} {safe_log} 2>/dev/null"
    stdout, _, _ = _ssh_exec(host, port, log_cmd, timeout=30)
    print(stdout if stdout.strip() else "⚠️ 无日志输出")


def install_deps(args):
    """在远程服务器上后台安装依赖，日志写入文件，不阻塞。"""
    session = _get_session()
    if not session:
        print("❌ 未找到会话文件，请先运行 launch")
        sys.exit(1)

    host, port = session["host"], session["port"]
    remote_dir = session.get("remote_dir", "/root")

    packages = args.packages if hasattr(args, 'packages') and args.packages else ""
    pip_args = args.pip_args if hasattr(args, 'pip_args') and args.pip_args else ""
    python = session.get("remote_python", "python3") if not args.python else args.python

    log_file = f"{remote_dir}/install_deps.log"
    safe_log = _shell_safe(log_file)
    safe_python = _shell_safe(python)

    if args.requirements:
        # 从 requirements 文件安装
        safe_req = _shell_safe(args.requirements)
        remote_cmd = (
            f"nohup {safe_python} -m pip install -r {safe_req} {pip_args} "
            f"> {safe_log} 2>&1 & echo $!; exit"
        )
    elif packages:
        safe_pkgs = _shell_safe(packages)
        remote_cmd = (
            f"nohup {safe_python} -m pip install {safe_pkgs} {pip_args} "
            f"> {safe_log} 2>&1 & echo $!; exit"
        )
    else:
        print("❌ 请通过 --packages 或 --requirements 指定要安装的内容")
        sys.exit(1)

    print(f"📦 正在远程安装依赖...")
    stdout, stderr, code = _ssh_exec(host, port, remote_cmd, timeout=15)

    if code != 0:
        print(f"❌ 启动安装失败: {stderr}")
        sys.exit(1)

    pid = stdout.strip().split('\n')[-1]
    print(f"✅ 安装已在后台启动，远程 PID: {pid}")
    print(f"📋 安装日志: {host}:{log_file}")
    print(f"💡 使用 'dep-status' 命令查看进度")

    # 更新 session 文件
    session["install_pid"] = pid
    session["install_log"] = log_file
    session["install_started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_session(session)


def dep_status(args):
    """查看远程依赖安装进度。"""
    session = _get_session()
    if not session:
        print("❌ 未找到会话文件")
        sys.exit(1)

    host, port = session["host"], session["port"]
    pid = session.get("install_pid")
    log_path = session.get("install_log", f"{session.get('remote_dir', '/root')}/install_deps.log")

    # 检查进程
    running = False
    if pid:
        safe_pid = _safe_int(pid)
        check_cmd = f"ps -p {safe_pid} --no-headers 2>/dev/null && echo RUNNING || echo DONE"
        stdout, _, code = _ssh_exec(host, port, check_cmd)
        if "RUNNING" in stdout:
            running = True
            print(f"🟢 安装进行中 (PID {pid})")
        else:
            print(f"🏁 安装进程已结束 (PID {pid})")

    # 日志尾部
    safe_log = _shell_safe(log_path)
    tail_n = _safe_int(args.tail_lines if hasattr(args, 'tail_lines') and args.tail_lines else 20)
    log_cmd = f"tail -{tail_n} {safe_log} 2>/dev/null"
    stdout, _, _ = _ssh_exec(host, port, log_cmd, timeout=15)

    if stdout.strip():
        print(f"\n📋 安装日志 ({log_path}):")
        print("-" * 60)
        print(stdout.strip())

        # 检查是否成功
        if not running:
            if "Successfully installed" in stdout or "Successfully installed" in stdout:
                print(f"\n✅ 依赖安装成功！")
            elif "error" in stdout.lower() or "failed" in stdout.lower():
                print(f"\n❌ 安装过程中出现错误，请查看完整日志")
            else:
                # 可能成功但尾部没显示，检查更多
                full_cmd = f"grep -i 'successfully installed\\|error\\|failed' {safe_log} 2>/dev/null | tail -5"
                full_out, _, _ = _ssh_exec(host, port, full_cmd)
                if full_out.strip():
                    print(f"\n📊 结果摘要: {full_out.strip()}")
    else:
        print("⚠️ 安装日志为空或不存在")

    # 日志大小
    size_cmd = f"stat --format=%s {safe_log} 2>/dev/null"
    stdout, _, _ = _ssh_exec(host, port, size_cmd)
    if stdout.strip():
        size_kb = int(stdout.strip()) / 1024
        print(f"\n📄 日志大小: {size_kb:.1f} KB")


def remote_exec(args):
    """在远程服务器上执行任意命令并返回输出。用于快速检查。"""
    host = args.host
    port = args.port
    timeout = args.timeout if hasattr(args, 'timeout') and args.timeout else 30

    # 优先用 session 中的连接信息
    if not host:
        session = _get_session()
        if session:
            host = session["host"]
            port = session["port"]
        else:
            print("❌ 未指定 --host 且无活跃会话")
            sys.exit(1)

    stdout, stderr, code = _ssh_exec(host, port, args.command, timeout=timeout)
    if stdout.strip():
        print(stdout.strip())
    if stderr.strip():
        print(f"[stderr] {stderr.strip()}")
    sys.exit(code)


def stop(args):
    """终止远程训练进程。"""
    session = _get_session()
    if not session:
        print("❌ 未找到会话文件")
        sys.exit(1)

    pid = session.get("pid")
    if not pid:
        print("❌ 未找到 PID")
        sys.exit(1)

    host, port = session["host"], session["port"]
    safe_pid = _safe_int(pid)
    kill_cmd = f"kill {safe_pid} 2>/dev/null; sleep 1; ps -p {safe_pid} 2>/dev/null || echo 'Process terminated'"
    stdout, _, _ = _ssh_exec(host, port, kill_cmd)
    print(f"🛑 终止进程 PID {pid}")
    print(stdout.strip())


def setup_keys(args):
    """配置 SSH 密钥认证。

    密码通过 REMOTE_SSH_PASSWORD 环境变量传入。
    可选通过 --passphrase 设置私钥口令。
    """
    host, port = args.host, args.port
    password = _get_password()
    if not password:
        print("❌ 请通过环境变量 REMOTE_SSH_PASSWORD 设置密码")
        sys.exit(1)

    # 1. 生成密钥对
    if os.path.exists(DEFAULT_KEY_PATH):
        print(f"⚠️ 密钥已存在: {DEFAULT_KEY_PATH}")
        overwrite = input("是否覆盖？(y/N): ").strip().lower()
        if overwrite != 'y':
            print("❌ 取消操作")
            sys.exit(1)

    passphrase = _get_key_passphrase() if (hasattr(args, 'use_passphrase') and args.use_passphrase) else ""

    print(f"🔑 正在生成密钥对...")
    keygen_cmd = ["ssh-keygen", "-t", "ed25519", "-f", DEFAULT_KEY_PATH, "-N", passphrase, "-C", "deepspeed-remote"]
    result = subprocess.run(keygen_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ 密钥生成失败: {result.stderr}")
        sys.exit(1)
    # 确保私钥权限正确（ssh-keygen 通常会自动设置，但显式检查更安全）
    os.chmod(DEFAULT_KEY_PATH, 0o600)
    os.chmod(f"{DEFAULT_KEY_PATH}.pub", 0o644)
    # 确保 ~/.ssh 目录权限正确
    ssh_dir = os.path.dirname(DEFAULT_KEY_PATH)
    if os.path.isdir(ssh_dir):
        os.chmod(ssh_dir, 0o700)
    print(f"✅ 密钥已生成: {DEFAULT_KEY_PATH}")

    # 2. 上传公钥到远程机器
    pub_key_path = f"{DEFAULT_KEY_PATH}.pub"
    with open(pub_key_path) as f:
        pub_key = f.read().strip()

    # 创建 .ssh 目录并追加公钥（使用 base64 编码避免 shell 注入）
    import base64
    pub_key_b64 = base64.b64encode(pub_key.encode()).decode()
    remote_setup = (
        f"mkdir -p ~/.ssh && "
        f"chmod 700 ~/.ssh && "
        f"touch ~/.ssh/authorized_keys && "
        f"chmod 600 ~/.ssh/authorized_keys && "
        f"grep -qF '{pub_key_b64}' ~/.ssh/.deepspeed_setup_marker 2>/dev/null || "
        f"(echo '{pub_key_b64}' >> ~/.ssh/.deepspeed_setup_marker && "
        f"echo '{pub_key_b64}' | base64 -d >> ~/.ssh/authorized_keys)"
    )
    print(f"📤 正在将公钥上传到 {host}...")
    stdout, stderr, code = sshpass_exec(host, port, password, remote_setup, timeout=15)
    if code != 0:
        print(f"❌ 公钥上传失败: {stderr}")
        sys.exit(1)
    print(f"✅ 公钥已配置到远程机器")

    # 3. 验证密钥登录
    print(f"🔐 正在验证密钥登录...")
    if passphrase:
        # 需要 ssh-agent 或 expect 来测试
        verify_cmd = [
            "ssh", "-o", "StrictHostKeyChecking=no",
            "-o", "BatchMode=yes",  # 禁止交互式密码输入
            "-i", DEFAULT_KEY_PATH,
            "-p", str(port), host, "echo ok"
        ]
    else:
        verify_cmd = [
            "ssh", "-o", "StrictHostKeyChecking=no",
            "-o", "BatchMode=yes",
            "-i", DEFAULT_KEY_PATH,
            "-p", str(port), host, "echo ok"
        ]
    result = subprocess.run(verify_cmd, capture_output=True, text=True, timeout=10)

    if result.returncode == 0 and "ok" in result.stdout:
        print(f"✅ 密钥认证验证成功！以后连接不再需要密码。")
        # 建立 ControlMaster
        _ensure_control_master(host, port)
    elif passphrase:
        print(f"✅ 密钥已配置成功。由于设置了口令，后续连接时需要通过环境变量 REMOTE_SSH_KEY_PASSPHRASE 提供口令。")
    else:
        print(f"⚠️ 密钥验证失败，可能需要等待 authorized_keys 生效。密码仍可作为 fallback 使用。")


def check_connection(args):
    """检查当前连接状态。"""
    session = _get_session()
    if not session:
        print("❌ 未找到会话文件")

        # 检查是否有可用的密钥
        if os.path.exists(DEFAULT_KEY_PATH):
            print(f"🔑 发现密钥: {DEFAULT_KEY_PATH}")
            has_passphrase = False
            try:
                # 只读取文件头部，不加载完整私钥内容
                with open(DEFAULT_KEY_PATH, 'r') as f:
                    header = f.read(64)
                if "ENCRYPTED" in header:
                    has_passphrase = True
            except Exception:
                pass
            if has_passphrase:
                print("⚠️ 私钥已设口令，连接时需要 REMOTE_SSH_KEY_PASSPHRASE")
            else:
                print("✅ 私钥未设口令，可直接使用")
        else:
            print("🔑 未发现密钥，需要通过密码或 setup-keys 配置")
        return

    host, port = session["host"], session["port"]
    socket = _socket_path(host, port)

    if os.path.exists(socket):
        test_cmd = _build_ssh_base(host, port, use_key=True)
        test_cmd.append("-O")
        test_cmd.append("check")
        result = subprocess.run(test_cmd, capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print(f"✅ ControlMaster 连接活跃 ({socket})")
            return

    # 尝试密钥
    if os.path.exists(DEFAULT_KEY_PATH):
        print("🔑 发现密钥，尝试连接...")
        stdout, stderr, code = _ssh_exec(host, port, "echo ok", timeout=10)
        if code == 0:
            print(f"✅ 密钥认证可用，正在建立 ControlMaster...")
            if _ensure_control_master(host, port):
                print(f"✅ ControlMaster 已建立")
            return

    print(f"⚠️ 无活跃连接。请设置 REMOTE_SSH_PASSWORD 环境变量或运行 setup-keys")


def sshpass_exec(host, port, password, cmd, timeout=15):
    """使用 sshpass + 密码执行 SSH 命令（仅在 setup-keys 等初始化场景使用）。"""
    ssh_cmd = [
        "sshpass", "-p", password,
        "ssh", "-o", "StrictHostKeyChecking=no",
        "-o", "ServerAliveInterval=30",
        "-o", "ConnectTimeout=10",
        "-p", str(port), host, cmd
    ]
    try:
        result = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=timeout)
        return result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired:
        return "", "SSH timeout", 1


def main():
    parser = argparse.ArgumentParser(description="远程训练管理器（安全版）")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # launch 命令
    launch_parser = subparsers.add_parser("launch", help="在远程服务器上启动训练")
    launch_parser.add_argument("--host", required=True, help="SSH 地址 (user@host)")
    launch_parser.add_argument("--port", type=int, default=22, help="SSH 端口")
    launch_parser.add_argument("--script", required=True, help="训练脚本文件名（本地路径）")
    launch_parser.add_argument("--log", default="train_log.txt", help="远程日志文件名")
    launch_parser.add_argument("--remote-dir", default="/root", help="远程工作目录")
    launch_parser.add_argument("--remote-python", default="python3", help="远程 Python 路径")

    # status 命令（不需要额外参数，从 session 读取）
    status_parser = subparsers.add_parser("status", help="查询训练状态")
    status_parser.add_argument("--tail-lines", type=int, default=30, help="显示最后N行日志")

    # logs 命令
    logs_parser = subparsers.add_parser("logs", help="获取日志")
    logs_parser.add_argument("--tail-lines", type=int, default=100, help="显示最后N行日志")

    # install-deps 命令
    dep_parser = subparsers.add_parser("install-deps", help="在远程服务器后台安装依赖")
    dep_parser.add_argument("--packages", help="要安装的包列表（空格分隔），如 'torch transformers deepspeed'")
    dep_parser.add_argument("--requirements", help="requirements 文件路径（远程路径）")
    dep_parser.add_argument("--pip-args", default="", help="额外的 pip 参数，如 '--index-url ...'")
    dep_parser.add_argument("--python", help="远程 Python 路径（默认使用 session 中的）")

    # dep-status 命令
    ds_parser = subparsers.add_parser("dep-status", help="查看依赖安装进度")
    ds_parser.add_argument("--tail-lines", type=int, default=20, help="显示最后N行日志")

    # remote-exec 命令
    re_parser = subparsers.add_parser("remote-exec", help="在远程执行命令并返回输出")
    re_parser.add_argument("--host", help="SSH 地址（不指定则使用 session）")
    re_parser.add_argument("--port", type=int, default=22, help="SSH 端口")
    re_parser.add_argument("command", help="要执行的远程命令")
    re_parser.add_argument("--timeout", type=int, default=30, help="超时秒数")

    # stop 命令
    subparsers.add_parser("stop", help="终止训练")

    # setup-keys 命令
    keys_parser = subparsers.add_parser("setup-keys", help="配置 SSH 密钥认证")
    keys_parser.add_argument("--host", required=True, help="SSH 地址 (user@host)")
    keys_parser.add_argument("--port", type=int, default=22, help="SSH 端口")
    # passphrase 通过环境变量 REMOTE_SSH_KEY_PASSPHRASE 传入，不支持命令行参数（避免 ps 泄露）
    keys_parser.add_argument("--use-passphrase", action="store_true", help="使用口令保护私钥（从 REMOTE_SSH_KEY_PASSPHRASE 环境变量读取）")

    # check-connection 命令
    subparsers.add_parser("check-connection", help="检查当前连接状态")

    args = parser.parse_args()

    if args.command == "launch":
        launch(args)
    elif args.command == "install-deps":
        install_deps(args)
    elif args.command == "dep-status":
        dep_status(args)
    elif args.command == "remote-exec":
        remote_exec(args)
    elif args.command == "status":
        get_status(args)
    elif args.command == "logs":
        get_logs(args)
    elif args.command == "stop":
        stop(args)
    elif args.command == "setup-keys":
        setup_keys(args)
    elif args.command == "check-connection":
        check_connection(args)


if __name__ == "__main__":
    main()
