"""Source for a sitecustomize guard used in offline verification runs.

Kaggle additionally disables networking at the container level. This guard
rejects Python-originated external connections while allowing local inference
servers and same-host distributed workers during box-based validation.
"""
SOURCE = r'''
import os
import socket
_original_connect = socket.socket.connect
_original_connect_ex = socket.socket.connect_ex
_original_getaddrinfo = socket.getaddrinfo
_allowed = {'localhost', '127.0.0.1', '::1', '0.0.0.0', socket.gethostname(), socket.getfqdn()}
for _host in list(_allowed):
    try:
        _allowed.update(x[4][0] for x in _original_getaddrinfo(_host, None))
    except Exception:
        pass
def _check(address):
    if isinstance(address, (tuple, list)):
        host = address[0]
        if host not in _allowed and not str(host).startswith('127.'):
            raise PermissionError('Offline inference: external network access is disabled')
def _connect(self, address):
    _check(address)
    return _original_connect(self, address)
def _connect_ex(self, address):
    _check(address)
    return _original_connect_ex(self, address)
def _getaddrinfo(host, *args, **kwargs):
    if host is not None and host not in _allowed and not str(host).startswith('127.'):
        raise PermissionError('Offline inference: external DNS is disabled')
    return _original_getaddrinfo(host, *args, **kwargs)
socket.socket.connect = _connect
socket.socket.connect_ex = _connect_ex
socket.getaddrinfo = _getaddrinfo
os.environ['ARC_OFFLINE_GUARD_ACTIVE'] = '1'
'''
