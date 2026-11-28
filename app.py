
import streamlit as st
import requests

st.set_page_config(page_title="Top Hunter Test")

st.title("🎯 TOP HUNTER")
st.subheader("OKX Connection Test")

if st.button("TEST OKX CONNECTION"):

    try:
        url = "https://openapi.okx.com/api/v5/public/instruments"

        response = requests.get(
            url,
            params={"instType": "SWAP"},
            timeout=20
        )

        st.write("HTTP Status:", response.status_code)

        response.raise_for_status()

        data = response.json()

        if data.get("code") != "0":
            st.error(data.get("msg", "API error"))
        else:
            instruments = [
                item for item in data["data"]
                if item.get("settleCcy") == "USDT"
                and item.get("state") == "live"
                and not item["instId"].startswith(("BTC-", "ETH-"))
            ]

            st.success("OKX CONNECTION SUCCESSFUL!")

            st.metric(
                "USDT perpetual contracts found",
                len(instruments)
            )

            st.write("Sample trading pairs:")
            st.write([
                item["instId"]
                for item in instruments[:15]
            ])

    except Exception as e:
        st.error(f"Connection failed: {e}")
