import requests

if __name__ == "__main__":
    token = "wPtlVMYedZDAvUKKAOYj5m3mlGZOVqrK"
    action="command"
    server=""
    data="/tp2 2312.2922 249.9913 -758.6636 146.61702 3 @10006"

    json_request = {
        "token": token,
        "action": action,
        "server": server,
        "data": data
    }

    # 发送POST请求
    response = requests.post(
        "http://127.0.0.1:443/opencommand/api",
        json=json_request,
        verify=False
    )
        # print(json_request)
        # print(response.json())

    print(response.json())