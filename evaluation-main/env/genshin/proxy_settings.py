# 代理配置
PROXY_HOST = "127.0.0.1"
# PROXY_PORT = 8365
PROXY_PORT = 8035

# 注册表路径
REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Internet Settings"


def connect_to_proxy():
    import winreg
    server_string = f"http={PROXY_HOST}:{PROXY_PORT};https={PROXY_HOST}:{PROXY_PORT}"
    
    key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, REG_PATH, 0, winreg.KEY_ALL_ACCESS)
    winreg.SetValueEx(key, "ProxyServer", 0, winreg.REG_SZ, server_string)
    winreg.SetValueEx(key, "ProxyEnable", 0, winreg.REG_DWORD, 1)
    winreg.CloseKey(key)
    
    print(f"已设置代理:  {server_string}")


def disconnect_from_proxy():
    import winreg
    key = winreg.OpenKey(winreg. HKEY_CURRENT_USER, REG_PATH, 0, winreg. KEY_ALL_ACCESS)
    winreg.SetValueEx(key, "ProxyEnable", 0, winreg.REG_DWORD, 0)
    winreg.CloseKey(key)
    
    print("已关闭代理")


if __name__ == "__main__":
    # 启用代理
    connect_to_proxy()
    
    # 禁用代理
    # disconnect_from_proxy()