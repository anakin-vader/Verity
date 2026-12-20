from pathlib import Path
import hashlib,socket,sys
def require(value,message):
 if not value:raise RuntimeError(message)
def sha(path):
 with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
class SocketPolicyError(RuntimeError):
    """An expected rejection before the socket operation reaches Windows."""

def make_pre_resolution_guards(attempts, native):
    """Check original destination arguments before any native address conversion."""
    def deny(operation):
        if len(attempts) < 64:
            attempts.append({'event': operation, 'blocked': True, 'stage': 'before_native_resolution'})
        raise SocketPolicyError('Pre-resolution policy rejected ' + operation)

    def host(value, operation):
        if type(value) is not str or value not in ('127.0.0.1', '::1'):
            deny(operation)

    def address(value, operation):
        if not isinstance(value, tuple) or len(value) not in (2, 4):
            deny(operation)
        host(value[0], operation)
        if type(value[1]) is not int or not 0 <= value[1] <= 65535:
            deny(operation)

    def guarded_bind(sock, destination):
        address(destination, 'socket.bind')
        return native['bind'](sock, destination)

    def guarded_connect(sock, destination):
        address(destination, 'socket.connect')
        return native['connect'](sock, destination)

    def guarded_connect_ex(sock, destination):
        address(destination, 'socket.connect_ex')
        return native['connect_ex'](sock, destination)

    def guarded_sendto(sock, data, *args):
        if len(args) not in (1, 2):
            deny('socket.sendto')
        address(args[-1], 'socket.sendto')
        return native['sendto'](sock, data, *args)

    def guarded_getaddrinfo(destination, port, family=0, type=0, proto=0, flags=0):
        host(destination, 'socket.getaddrinfo')
        return native['getaddrinfo'](destination, port, family, type, proto, flags)

    def guarded_gethostbyname(destination):
        host(destination, 'socket.gethostbyname')
        if destination != '127.0.0.1':
            deny('socket.gethostbyname')
        return native['gethostbyname'](destination)

    def guarded_gethostbyname_ex(destination):
        host(destination, 'socket.gethostbyname_ex')
        if destination != '127.0.0.1':
            deny('socket.gethostbyname_ex')
        return native['gethostbyname_ex'](destination)

    def guarded_gethostbyaddr(destination):
        # Reverse DNS is not needed by the localhost acceptance server.
        deny('socket.gethostbyaddr')

    def guarded_getnameinfo(destination, flags):
        address(destination, 'socket.getnameinfo')
        numeric = socket.NI_NUMERICHOST | socket.NI_NUMERICSERV
        if type(flags) is not int or flags & numeric != numeric:
            deny('socket.getnameinfo')
        return native['getnameinfo'](destination, flags)

    return {'bind': guarded_bind, 'connect': guarded_connect, 'connect_ex': guarded_connect_ex,
            'sendto': guarded_sendto, 'getaddrinfo': guarded_getaddrinfo,
            'gethostbyname': guarded_gethostbyname, 'gethostbyname_ex': guarded_gethostbyname_ex,
            'gethostbyaddr': guarded_gethostbyaddr, 'getnameinfo': guarded_getnameinfo}

def make_socket_policy(attempts):
    # A private stdlib entry point is deliberately pinned to this qualified runtime.
    require(sha(Path(socket.__file__)) in ('7d4d4c66e6f4bcc961ab462c4f08002ca97def8713a4be1c7373bdbd970a5274', '423c823130b3e26ebf5bd5645cf1d263d5e3e23c1ffcd02ddd54acb60eb7d6b5'), 'Socket implementation changed')
    fallback_code = socket._fallback_socketpair.__code__
    require(socket.socketpair.__code__ is fallback_code, 'Unexpected Windows socketpair implementation')
    method_names = ('bind', 'connect', 'connect_ex', 'sendto')
    resolver_names = ('getaddrinfo', 'gethostbyname', 'gethostbyname_ex', 'gethostbyaddr', 'getnameinfo')
    require(not getattr(socket.socket.connect, '_verity_pre_resolution_guard', False), 'Socket guards already installed')
    native = {name: getattr(socket.socket, name) for name in method_names}
    native.update({name: getattr(socket, name) for name in resolver_names})
    guards = make_pre_resolution_guards(attempts, native)

    def deny(event):
        if len(attempts) < 64:
            attempts.append({'event': event, 'blocked': True})
        raise SocketPolicyError('Socket policy rejected ' + event)

    def audit(event, args):
        if event == 'socket.bind':
            sock, address = args
            ipv4_tcp = sock.family == socket.AF_INET and sock.type == socket.SOCK_STREAM
            if ipv4_tcp and address == ('127.0.0.1', 8104):
                return
            frame = sys._getframe(1)
            try:
                # Only our exact wrapper may sit between native bind and the
                # already-qualified fallback callsite. Do not search the stack.
                if frame.f_code is guards['bind'].__code__:
                    frame = frame.f_back
                internal_pair = (ipv4_tcp and address == ('127.0.0.1', 0)
                                 and frame.f_code is fallback_code and frame.f_locals.get('lsock') is sock
                                 and frame.f_locals.get('family') == socket.AF_INET
                                 and frame.f_locals.get('type') == socket.SOCK_STREAM
                                 and frame.f_locals.get('proto') == 0)
            finally:
                del frame
            if not internal_pair:
                deny(event)
        elif event in ('socket.connect', 'socket.sendto'):
            address = args[-1]
            if not isinstance(address, tuple) or address[0] not in ('127.0.0.1', '::1'):
                deny(event)
        elif event in ('socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'):
            if not args or args[0] not in ('127.0.0.1', '::1'):
                deny(event)
    for name in method_names:
        guards[name]._verity_pre_resolution_guard = True
        setattr(socket.socket, name, guards[name])
    for name in resolver_names:
        setattr(socket, name, guards[name])
    return audit

def install():
 attempts=[]
 sys.addaudithook(make_socket_policy(attempts))
 return attempts
