// Real Web Bluetooth + ESP-IDF Protocomm Security 2 (SRP6a + AES-256-GCM + Protobuf)
// Compatible with ESP32-C3 Lab212_BLE_Provisioning (ESP-IDF v5.1)
(function () {
  'use strict';

  const DEFAULT_SERVICE_UUID = '021a9004-0382-4aea-bff4-6b3f1c5adfb4';
  const DESC_USER_DESCRIPTION = '00002901-0000-1000-8000-00805f9b34fb';

  // Deterministic ESP-IDF wifi_prov_scheme_ble characteristic UUIDs derived from DEFAULT_SERVICE_UUID
  const KNOWN_ENDPOINTS = [
    { name: 'prov-session', uuid: '021aff51-0382-4aea-bff4-6b3f1c5adfb4' },
    { name: 'prov-config', uuid: '021aff52-0382-4aea-bff4-6b3f1c5adfb4' },
    { name: 'prov-scan', uuid: '021aff50-0382-4aea-bff4-6b3f1c5adfb4' },
    { name: 'proto-ver', uuid: '021aff53-0382-4aea-bff4-6b3f1c5adfb4' },
    { name: 'prov-ctrl', uuid: '021aff4f-0382-4aea-bff4-6b3f1c5adfb4' },
    { name: 'custom-data', uuid: '021aff54-0382-4aea-bff4-6b3f1c5adfb4' },
  ];

  const SHORT_UUID_MAP = {
    ff4f: 'prov-ctrl',
    ff50: 'prov-scan',
    ff51: 'prov-session',
    ff52: 'prov-config',
    ff53: 'proto-ver',
    ff54: 'custom-data',
  };

  function delay(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function withTimeout(promise, ms, label) {
    let timerId = null;
    const timeoutPromise = new Promise((_, reject) => {
      timerId = setTimeout(() => {
        reject(new Error((label || 'BLE operation') + ' quá thời gian (' + Math.round(ms / 1000) + 's)'));
      }, ms);
    });
    return Promise.race([promise, timeoutPromise]).finally(() => {
      if (timerId !== null) clearTimeout(timerId);
    });
  }

  function toUint8Array(val) {
    if (!val) return new Uint8Array(0);
    if (val instanceof Uint8Array) {
      return new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
    }
    if (val instanceof ArrayBuffer) {
      return new Uint8Array(val);
    }
    if (ArrayBuffer.isView(val)) {
      return new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
    }
    if (val.value) {
      return toUint8Array(val.value);
    }
    return new Uint8Array(0);
  }

  function ensureWebCrypto() {
    if (typeof crypto === 'undefined' || !crypto.subtle) {
      throw new Error(
        'Trình duyệt không hỗ trợ Web Crypto API (crypto.subtle) trên kết nối HTTP thường. Trên Bluefy iPhone, hãy mở ứng dụng bằng link HTTPS (ví dụ https://vibeapp0101.web.app).'
      );
    }
  }

  // RFC 5054 3072-bit safe prime N and generator g = 5 (matching ESP-IDF srp6a.py NG_3072)
  const SRP_N_HEX =
    'FFFFFFFFFFFFFFFFC90FDAA22168C2' +
    '34C4C6628B80DC1CD129024E088A67CC74020BBEA63B139B22514A08798E' +
    '3404DDEF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245E485B5' +
    '76625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7EDEE386BFB5A899FA5AE' +
    '9F24117C4B1FE649286651ECE45B3DC2007CB8A163BF0598DA48361C55D3' +
    '9A69163FA8FD24CF5F83655D23DCA3AD961C62F356208552BB9ED5290770' +
    '96966D670C354E4ABC9804F1746C08CA18217C32905E462E36CE3BE39E77' +
    '2C180E86039B2783A2EC07A28FB5C55DF06F4C52C9DE2BCBF69558171839' +
    '95497CEA956AE515D2261898FA051015728E5A8AAAC42DAD33170D04507A' +
    '33A85521ABDF1CBA64ECFB850458DBEF0A8AEA71575D060C7DB3970F85A6' +
    'E1E4C7ABF5AE8CDB0933D71E8C94E04A25619DCEE3D2261AD2EE6BF12FFA' +
    '06D98A0864D87602733EC86A64521F2B18177B200CBBE117577A615D6C77' +
    '0988C0BAD946E208E24FA074E5AB3143DB5BFCE0FD108E4B82D120A93AD2' +
    'CAFFFFFFFFFFFFFFFF';
  const SRP_N = BigInt('0x' + SRP_N_HEX);
  const SRP_G = 5n;
  const SRP_N_BYTES_LEN = 384; // 3072 / 8

  const textEncoder = new TextEncoder();
  const textDecoder = new TextDecoder();

  // ---- Byte & BigInt helpers (exact match to ESP-IDF convenience.py) ----
  function bytesToBigInt(bytes) {
    let hex = '';
    for (let i = 0; i < bytes.length; i++) {
      hex += bytes[i].toString(16).padStart(2, '0');
    }
    return hex.length ? BigInt('0x' + hex) : 0n;
  }

  function bigIntToBytes(n) {
    if (n === 0n) return new Uint8Array([0]);
    let hex = n.toString(16);
    if (hex.length % 2 !== 0) hex = '0' + hex;
    const out = new Uint8Array(hex.length / 2);
    for (let i = 0; i < out.length; i++) {
      out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
    }
    return out;
  }

  function padBytesLeft(bytes, width) {
    if (bytes.length >= width) return bytes;
    const out = new Uint8Array(width);
    out.set(bytes, width - bytes.length);
    return out;
  }

  function concatBytes(...arrays) {
    let total = 0;
    for (const a of arrays) total += a.length;
    const out = new Uint8Array(total);
    let offset = 0;
    for (const a of arrays) {
      out.set(a, offset);
      offset += a.length;
    }
    return out;
  }

  function bytesEqual(a, b) {
    if (!a || !b || a.length !== b.length) return false;
    let diff = 0;
    for (let i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
    return diff === 0;
  }

  function modPow(base, exp, mod) {
    let result = 1n;
    base = ((base % mod) + mod) % mod;
    while (exp > 0n) {
      if ((exp & 1n) === 1n) result = (result * base) % mod;
      exp >>= 1n;
      base = (base * base) % mod;
    }
    return result;
  }

  async function sha512(...chunks) {
    ensureWebCrypto();
    const data = concatBytes(...chunks);
    const digest = await crypto.subtle.digest('SHA-512', data);
    return new Uint8Array(digest);
  }

  // ---- Minimal Proto3 wire encoder/decoder ----
  function encodeVarint(val) {
    let v = BigInt(val);
    if (v < 0n) v = BigInt.asUintN(64, v);
    const out = [];
    while (v >= 0x80n) {
      out.push(Number((v & 0x7fn) | 0x80n));
      v >>= 7n;
    }
    out.push(Number(v));
    return new Uint8Array(out);
  }

  function pbVarint(fieldNum, value) {
    const tag = encodeVarint((fieldNum << 3) | 0);
    return concatBytes(tag, encodeVarint(value));
  }

  function pbBytes(fieldNum, bytes) {
    const tag = encodeVarint((fieldNum << 3) | 2);
    const len = encodeVarint(bytes.length);
    return concatBytes(tag, len, bytes);
  }

  function pbDecodeFields(buf) {
    const fields = [];
    let pos = 0;
    while (pos < buf.length) {
      let tag = 0n;
      let shift = 0n;
      while (pos < buf.length) {
        const b = buf[pos++];
        tag |= BigInt(b & 0x7f) << shift;
        if ((b & 0x80) === 0) break;
        shift += 7n;
      }
      const fieldNum = Number(tag >> 3n);
      const wireType = Number(tag & 7n);
      if (wireType === 0) {
        let val = 0n;
        let vshift = 0n;
        while (pos < buf.length) {
          const b = buf[pos++];
          val |= BigInt(b & 0x7f) << vshift;
          if ((b & 0x80) === 0) break;
          vshift += 7n;
        }
        fields.push({ fieldNum, wireType, value: Number(BigInt.asIntN(32, val)), bigValue: val });
      } else if (wireType === 2) {
        let len = 0;
        let lshift = 0;
        while (pos < buf.length) {
          const b = buf[pos++];
          len |= (b & 0x7f) << lshift;
          if ((b & 0x80) === 0) break;
          lshift += 7;
        }
        const bytes = buf.slice(pos, pos + len);
        pos += len;
        fields.push({ fieldNum, wireType, bytes });
      } else if (wireType === 5) {
        pos += 4;
      } else if (wireType === 1) {
        pos += 8;
      } else {
        throw new Error('Unsupported protobuf wire type: ' + wireType);
      }
    }
    return fields;
  }

  function pbFirst(fields, fieldNum) {
    return fields.find((f) => f.fieldNum === fieldNum) || null;
  }

  // ---- SRP6a + Protocomm Security 2 (exact match to ESP-IDF srp6a.py & security2.py) ----
  class EspSecurity2 {
    constructor(username, password, secPatchVer) {
      this.username = username;
      this.password = password;
      this.secPatchVer = secPatchVer || 0;
      this.a = 0n;
      this.A = 0n;
      this.k = 0n;
      this.K = null;
      this.H_AMK = null;
      this.authenticated = false;
      this.aesKey = null;
      this.nonce = null;
    }

    async init() {
      const binN = bigIntToBytes(SRP_N);
      const binG = padBytesLeft(bigIntToBytes(SRP_G), SRP_N_BYTES_LEN);
      this.k = bytesToBigInt(await sha512(binN, binG));

      const rand = new Uint8Array(32);
      crypto.getRandomValues(rand);
      rand[0] |= 0x80; // get_random_of_length(32)
      this.a = bytesToBigInt(rand);
      this.A = modPow(SRP_G, this.a, SRP_N);
    }

    async _hNXorG() {
      const binN = bigIntToBytes(SRP_N);
      const binG = padBytesLeft(bigIntToBytes(SRP_G), binN.length);
      const hN = await sha512(binN);
      const hg = await sha512(binG);
      const out = new Uint8Array(hN.length);
      for (let i = 0; i < hN.length; i++) out[i] = hN[i] ^ hg[i];
      return out;
    }

    async calculateX(saltBytes) {
      // Exact match to ESP-IDF esp_srp.c: SHA512(raw_salt || SHA512(username + ':' + password))
      const innerDigest = await sha512(
        textEncoder.encode(this.username + ':' + this.password)
      );
      const xDigest = await sha512(saltBytes, innerDigest);
      return bytesToBigInt(xDigest);
    }

    buildCmd0() {
      const userBytes = textEncoder.encode(this.username);
      const pubBytes = bigIntToBytes(this.A);
      const sc0 = concatBytes(pbBytes(1, userBytes), pbBytes(2, pubBytes));
      // Sec2Payload: msg = 0 (S2Session_Command0), sc0 = field 20
      const sec2 = concatBytes(pbVarint(1, 0), pbBytes(20, sc0));
      // SessionData: sec_ver = 2 (SecScheme2), sec2 = field 12
      return concatBytes(pbVarint(2, 2), pbBytes(12, sec2));
    }

    async processResp0AndBuildCmd1(respBytes) {
      const top = pbDecodeFields(respBytes);
      const secVer = pbFirst(top, 2)?.value ?? 0;
      if (secVer !== 2) throw new Error('Thiết bị không dùng Security 2 (sec_ver=' + secVer + ')');
      const sec2Field = pbFirst(top, 12);
      if (!sec2Field) throw new Error('Thiếu Sec2Payload trong Resp0');
      const sec2 = pbDecodeFields(sec2Field.bytes);
      const sr0Field = pbFirst(sec2, 21);
      if (!sr0Field) throw new Error('Thiếu S2SessionResp0');
      const sr0 = pbDecodeFields(sr0Field.bytes);
      const status = pbFirst(sr0, 1)?.value ?? 0;
      if (status !== 0) throw new Error('ESP32 từ chối Session Cmd0 (status=' + status + ')');

      const bytesB = pbFirst(sr0, 2)?.bytes;
      const bytesSalt = pbFirst(sr0, 3)?.bytes;
      if (!bytesB || !bytesSalt) throw new Error('Thiếu device_pubkey hoặc device_salt');

      const B = bytesToBigInt(bytesB);
      if (B % SRP_N === 0n) throw new Error('SRP6a safety check failed (B % N == 0)');

      const uDigest = await sha512(
        padBytesLeft(bigIntToBytes(this.A), SRP_N_BYTES_LEN),
        padBytesLeft(bigIntToBytes(B), SRP_N_BYTES_LEN)
      );
      const u = bytesToBigInt(uDigest);
      if (u === 0n) throw new Error('SRP6a safety check failed (u == 0)');

      const x = await this.calculateX(bytesSalt);
      const v = modPow(SRP_G, x, SRP_N);
      const kv = (this.k * v) % SRP_N;
      const base = (B - kv + SRP_N) % SRP_N;
      const S = modPow(base, this.a + u * x, SRP_N);

      this.K = await sha512(bigIntToBytes(S));

      const hNXorG = await this._hNXorG();
      const hUser = await sha512(textEncoder.encode(this.username));
      const M = await sha512(
        hNXorG,
        hUser,
        bytesSalt,
        bigIntToBytes(this.A),
        bytesB,
        this.K
      );

      this.H_AMK = await sha512(bigIntToBytes(this.A), M, this.K);

      const sc1 = pbBytes(1, M);
      const sec2Out = concatBytes(pbVarint(1, 2), pbBytes(22, sc1));
      return concatBytes(pbVarint(2, 2), pbBytes(12, sec2Out));
    }

    async processResp1(respBytes) {
      const top = pbDecodeFields(respBytes);
      const secVer = pbFirst(top, 2)?.value ?? 0;
      if (secVer !== 2) throw new Error('Unsupported security scheme in Resp1');
      const sec2Field = pbFirst(top, 12);
      if (!sec2Field) throw new Error('Thiếu Sec2Payload trong Resp1');
      const sec2 = pbDecodeFields(sec2Field.bytes);
      const sr1Field = pbFirst(sec2, 23);
      if (!sr1Field) throw new Error('Thiếu S2SessionResp1');
      const sr1 = pbDecodeFields(sr1Field.bytes);
      const status = pbFirst(sr1, 1)?.value ?? 0;
      if (status !== 0) {
        throw new Error('Sai Username hoặc PoP (ESP32 trả về status=' + status + ')');
      }

      const deviceProof = pbFirst(sr1, 2)?.bytes;
      const deviceNonce = pbFirst(sr1, 3)?.bytes;
      if (!deviceProof || !deviceNonce) throw new Error('Thiếu device_proof hoặc device_nonce');

      if (!bytesEqual(this.H_AMK, deviceProof)) {
        throw new Error('Xác thực Device Proof thất bại! Kiểm tra lại Username / PoP.');
      }

      this.authenticated = true;
      const keyBytes = this.K.slice(0, 32); // First 256 bits of 512-bit shared secret
      this.nonce = new Uint8Array(deviceNonce);
      this.aesKey = await crypto.subtle.importKey(
        'raw',
        keyBytes,
        { name: 'AES-GCM' },
        false,
        ['encrypt', 'decrypt']
      );
    }

    _incrementNonce() {
      if (this.secPatchVer === 1) {
        const view = new DataView(this.nonce.buffer, this.nonce.byteOffset, this.nonce.byteLength);
        const counter = view.getUint32(8, false);
        if (counter === 0xffffffff) throw new Error('Nonce counter overflow');
        view.setUint32(8, counter + 1, false);
      }
    }

    async encrypt(plainBytes) {
      const ct = await crypto.subtle.encrypt(
        { name: 'AES-GCM', iv: this.nonce, tagLength: 128 },
        this.aesKey,
        plainBytes
      );
      this._incrementNonce();
      return new Uint8Array(ct);
    }

    async decrypt(cipherBytes) {
      const pt = await crypto.subtle.decrypt(
        { name: 'AES-GCM', iv: this.nonce, tagLength: 128 },
        this.aesKey,
        cipherBytes
      );
      this._incrementNonce();
      return new Uint8Array(pt);
    }
  }

  // ---- Web Bluetooth Session Controller ----
  const state = {
    device: null,
    server: null,
    service: null,
    endpoints: {},
    sec: null,
    secPatchVer: 0,
    protoVerRaw: '',
    sessionEstablished: false,
    sessionKeySignature: '',
  };

  function isSupported() {
    return typeof navigator !== 'undefined' && typeof navigator.bluetooth !== 'undefined';
  }

  async function disconnect() {
    try {
      if (state.device && state.device.gatt && state.device.gatt.connected) {
        state.device.gatt.disconnect();
      }
    } catch (_) {}
    state.server = null;
    state.service = null;
    state.endpoints = {};
    state.sec = null;
    state.sessionEstablished = false;
    state.sessionKeySignature = '';
  }

  async function discoverEspEndpoints(server) {
    const service = await withTimeout(
      server.getPrimaryService(DEFAULT_SERVICE_UUID),
      10000,
      'Tìm ESP32 Provisioning Service'
    );
    state.service = service;

    const endpoints = {};

    // Strategy 1 (Proven on Bluefy iOS & Chrome): list characteristics and map directly by ESP-IDF 16-bit UUID suffix.
    // NEVER call ch.getDescriptor(0x2901) / desc.readValue() for known endpoints because Bluefy iOS hangs forever on getDescriptor().
    try {
      const chars = await withTimeout(
        service.getCharacteristics(),
        6000,
        'Liệt kê GATT characteristics'
      );
      for (const ch of chars) {
        const uuidLower = (ch.uuid || '').toLowerCase();
        const shortHex = uuidLower.length >= 8 ? uuidLower.slice(4, 8) : uuidLower;
        const epName = SHORT_UUID_MAP[shortHex] || uuidLower;
        if (epName && !endpoints[epName]) {
          endpoints[epName] = ch;
        }
      }
    } catch (_) {
      // Fallback below
    }

    // Strategy 2 (Fallback): fetch known ESP-IDF characteristics individually by UUID (lowercase & uppercase)
    if (!endpoints['prov-session']) {
      for (const ep of KNOWN_ENDPOINTS) {
        if (endpoints[ep.name]) continue;
        for (const candidateUuid of [ep.uuid, ep.uuid.toUpperCase()]) {
          try {
            const ch = await withTimeout(
              service.getCharacteristic(candidateUuid),
              3500,
              'Tìm endpoint ' + ep.name
            );
            if (ch) {
              endpoints[ep.name] = ch;
              break;
            }
          } catch (_) {}
        }
      }
    }

    state.endpoints = endpoints;
    return endpoints;
  }

  async function autoConnectByName(exactName) {
    const target = (exactName || '').trim();
    if (!isSupported() || !target) {
      return JSON.stringify({ autoConnected: false, reason: 'unsupported' });
    }

    // 1. Reuse current connected or previously selected device in this tab
    if (state.device && state.device.name === target) {
      try {
        if (state.server && state.server.connected && state.endpoints['prov-session']) {
          return JSON.stringify({
            autoConnected: true,
            name: state.device.name || target,
            id: state.device.id || '',
            connected: true,
            isEspProv: true,
            endpoints: Object.keys(state.endpoints),
            services: [DEFAULT_SERVICE_UUID],
          });
        }
        const server = await withTimeout(
          state.device.gatt.connect(),
          8000,
          'Tự kết nối BLE tới ' + target
        );
        state.server = server;
        await delay(250);
        const endpoints = await discoverEspEndpoints(server);
        if (endpoints['prov-session']) {
          return JSON.stringify({
            autoConnected: true,
            name: state.device.name || target,
            id: state.device.id || '',
            connected: true,
            isEspProv: true,
            endpoints: Object.keys(endpoints),
            services: [DEFAULT_SERVICE_UUID],
          });
        }
      } catch (_) {}
    }

    // 2. Auto-connect previously permitted BLE device via navigator.bluetooth.getDevices() (no user gesture needed)
    if (typeof navigator.bluetooth.getDevices === 'function') {
      try {
        const devices = await navigator.bluetooth.getDevices();
        const match = devices.find((d) => d && d.name === target);
        if (match) {
          if (typeof match.watchAdvertisements === 'function') {
            try {
              const ac = new AbortController();
              await new Promise((resolve) => {
                const timer = setTimeout(() => {
                  ac.abort();
                  resolve();
                }, 2200);
                match.addEventListener(
                  'advertisementreceived',
                  () => {
                    clearTimeout(timer);
                    ac.abort();
                    resolve();
                  },
                  { once: true }
                );
                match.watchAdvertisements({ signal: ac.signal }).catch(() => {
                  clearTimeout(timer);
                  resolve();
                });
              });
            } catch (_) {}
          }

          state.device = match;
          match.addEventListener('gattserverdisconnected', () => {
            state.sessionEstablished = false;
            state.sec = null;
          });
          const server = await withTimeout(
            match.gatt.connect(),
            10000,
            'Tự kết nối BLE tới ' + target
          );
          state.server = server;
          await delay(300);
          const endpoints = await discoverEspEndpoints(server);
          if (endpoints['prov-session']) {
            return JSON.stringify({
              autoConnected: true,
              name: match.name || target,
              id: match.id || '',
              connected: true,
              isEspProv: true,
              endpoints: Object.keys(endpoints),
              services: [DEFAULT_SERVICE_UUID],
            });
          }
        }
      } catch (_) {}
    }

    return JSON.stringify({ autoConnected: false, reason: 'not_paired' });
  }

  async function requestAndConnect(prefix, acceptAll, exactName) {
    if (!isSupported()) {
      throw new Error(
        'Trình duyệt hiện tại không hỗ trợ Web Bluetooth API. Hãy mở bằng Chrome/Edge trên Laptop Windows hoặc Android (trên iPhone dùng app Bluefy).'
      );
    }

    await disconnect();

    const trimmedExact = (exactName || '').trim();
    const options = acceptAll
      ? {
          acceptAllDevices: true,
          optionalServices: [DEFAULT_SERVICE_UUID],
        }
      : trimmedExact
        ? {
            filters: [{ name: trimmedExact }],
            optionalServices: [DEFAULT_SERVICE_UUID],
          }
        : {
            filters: [
              { namePrefix: prefix || 'PROV_' },
              { services: [DEFAULT_SERVICE_UUID] },
            ],
            optionalServices: [DEFAULT_SERVICE_UUID],
          };

    const device = await navigator.bluetooth.requestDevice(options);
    state.device = device;
    device.addEventListener('gattserverdisconnected', () => {
      state.sessionEstablished = false;
      state.sec = null;
    });

    const server = await withTimeout(
      device.gatt.connect(),
      15000,
      'Kết nối BLE GATT tới ' + (device.name || 'ESP32')
    );
    state.server = server;

    // Give iOS CoreBluetooth / Bluefy a brief moment after connect + MTU exchange before querying services
    await delay(300);

    let isEspProv = false;
    let endpoints = {};
    let discoveredServices = [];

    try {
      endpoints = await discoverEspEndpoints(server);
      isEspProv = Boolean(endpoints['prov-session']);
      if (isEspProv) {
        discoveredServices = [DEFAULT_SERVICE_UUID];
      }
    } catch (_) {
      // Connected to a real non-ESP BLE device
      isEspProv = false;
      if (typeof server.getPrimaryServices === 'function') {
        try {
          const services = await withTimeout(
            server.getPrimaryServices(),
            3000,
            'Liệt kê GATT services'
          );
          discoveredServices = services.map((s) => s.uuid);
        } catch (_) {}
      }
    }

    return JSON.stringify({
      name: device.name || '(Không tên)',
      id: device.id || '',
      connected: Boolean(server && server.connected),
      isEspProv,
      endpoints: Object.keys(endpoints),
      services: discoveredServices,
    });
  }

  async function writeCharacteristicWithResponse(ch, payload, epName) {
    const tightPayload =
      payload instanceof Uint8Array &&
      payload.byteOffset === 0 &&
      payload.byteLength === payload.buffer.byteLength
        ? payload
        : new Uint8Array(payload);

    if (typeof ch.writeValueWithResponse === 'function') {
      try {
        await withTimeout(
          ch.writeValueWithResponse(tightPayload),
          10000,
          'Ghi BLE (' + epName + ')'
        );
        return;
      } catch (err) {
        const msg = String(err || '');
        if (
          typeof ch.writeValue === 'function' &&
          (err instanceof TypeError || msg.includes('NotSupported') || msg.includes('not a function'))
        ) {
          await withTimeout(ch.writeValue(tightPayload), 10000, 'Ghi BLE fallback (' + epName + ')');
          return;
        }
        throw err;
      }
    }
    if (typeof ch.writeValue === 'function') {
      await withTimeout(ch.writeValue(tightPayload), 10000, 'Ghi BLE (' + epName + ')');
      return;
    }
    throw new Error('Characteristic "' + epName + '" không hỗ trợ ghi dữ liệu BLE.');
  }

  async function sendRaw(epName, bytes) {
    if (!state.server || !state.server.connected) {
      if (state.device && state.device.gatt) {
        state.server = await withTimeout(
          state.device.gatt.connect(),
          10000,
          'Kết nối lại BLE GATT'
        );
        await delay(300);
        await discoverEspEndpoints(state.server);
      } else {
        throw new Error('Chưa kết nối thiết bị Bluetooth BLE nào.');
      }
    }
    const ch = state.endpoints[epName];
    if (!ch) {
      throw new Error('Không tìm thấy GATT endpoint "' + epName + '" trên thiết bị BLE.');
    }

    await writeCharacteristicWithResponse(ch, bytes, epName);

    // Small settle delay prevents CoreBluetooth/Bluefy "GATT operation already in progress" race
    await delay(40);

    const dv = await withTimeout(ch.readValue(), 10000, 'Đọc phản hồi BLE (' + epName + ')');
    const out = toUint8Array(dv);
    if (out.length === 0 && ch.value) {
      return toUint8Array(ch.value);
    }
    return out;
  }

  async function ensureSession(username, pop) {
    const sig = (state.device?.id || '') + '|' + username + '|' + pop;
    if (state.sessionEstablished && state.sec && state.sessionKeySignature === sig && state.server?.connected) {
      return;
    }

    if (!state.endpoints['prov-session']) {
      throw new Error(
        'Thiết bị BLE đã kết nối không có dịch vụ ESP32 Provisioning (prov-session). Hãy chọn thiết bị PROV_xxxxxx từ ESP32-C3.'
      );
    }

    // 1. Read proto-ver to detect sec_patch_ver (0 or 1)
    let secPatchVer = 0;
    if (state.endpoints['proto-ver']) {
      try {
        const verBytes = await sendRaw('proto-ver', textEncoder.encode('---'));
        const verStr = textDecoder.decode(verBytes);
        state.protoVerRaw = verStr;
        const parsed = JSON.parse(verStr);
        secPatchVer = parsed?.prov?.sec_patch_ver ?? 0;
      } catch (_) {
        secPatchVer = 0;
      }
    }
    state.secPatchVer = secPatchVer;

    // 2. Establish Security 2 (SRP6a) session
    const sec = new EspSecurity2(username || 'wifiprov', pop || 'abcd1234', secPatchVer);
    await sec.init();

    const cmd0 = sec.buildCmd0();
    const resp0 = await sendRaw('prov-session', cmd0);
    const cmd1 = await sec.processResp0AndBuildCmd1(resp0);
    const resp1 = await sendRaw('prov-session', cmd1);
    await sec.processResp1(resp1);

    state.sec = sec;
    state.sessionEstablished = true;
    state.sessionKeySignature = sig;
  }

  async function scanWifiDetailedRaw(username, pop) {
    await ensureSession(username, pop);

    // 1. CmdScanStart: msg=0, cmd_scan_start (field 10): blocking=1, passive=0, group_channels=0, period_ms=120
    const cmdStartInner = concatBytes(pbVarint(1, 1), pbVarint(4, 120));
    const cmdStart = concatBytes(pbVarint(1, 0), pbBytes(10, cmdStartInner));
    const respStartEnc = await sendRaw('prov-scan', await state.sec.encrypt(cmdStart));
    const respStart = pbDecodeFields(await state.sec.decrypt(respStartEnc));
    if ((pbFirst(respStart, 2)?.value ?? 0) !== 0) {
      throw new Error('ESP32 báo lỗi khi bắt đầu quét Wi-Fi');
    }

    // 2. Poll CmdScanStatus until scan_finished
    let count = 0;
    for (let attempt = 0; attempt < 15; attempt++) {
      const cmdStatus = concatBytes(pbVarint(1, 2), pbBytes(12, new Uint8Array(0)));
      const respStatusEnc = await sendRaw('prov-scan', await state.sec.encrypt(cmdStatus));
      const respStatus = pbDecodeFields(await state.sec.decrypt(respStatusEnc));
      const statusInnerField = pbFirst(respStatus, 13);
      if (statusInnerField) {
        const statusInner = pbDecodeFields(statusInnerField.bytes);
        const finished = Boolean(pbFirst(statusInner, 1)?.value);
        count = pbFirst(statusInner, 2)?.value ?? 0;
        if (finished) break;
      }
      await new Promise((r) => setTimeout(r, 400));
    }

    // 3. Fetch results in chunks of 4 (BLE 256-byte limit)
    const detailed = [];
    const seen = new Map();
    let index = 0;
    while (index < count) {
      const batch = Math.min(4, count - index);
      const cmdResInner = concatBytes(pbVarint(1, index), pbVarint(2, batch));
      const cmdRes = concatBytes(pbVarint(1, 4), pbBytes(14, cmdResInner));
      const respResEnc = await sendRaw('prov-scan', await state.sec.encrypt(cmdRes));
      const respRes = pbDecodeFields(await state.sec.decrypt(respResEnc));
      const resInnerField = pbFirst(respRes, 15);
      if (resInnerField) {
        const resInner = pbDecodeFields(resInnerField.bytes);
        for (const f of resInner) {
          if (f.fieldNum === 1 && f.bytes) {
            const entryFields = pbDecodeFields(f.bytes);
            const ssidBytes = pbFirst(entryFields, 1)?.bytes;
            if (ssidBytes) {
              const ssid = textDecoder.decode(ssidBytes).replace(/\0/g, '').trim();
              const channel = pbFirst(entryFields, 2)?.value ?? 0;
              const rssi = pbFirst(entryFields, 3)?.value ?? -100;
              const auth = pbFirst(entryFields, 5)?.value ?? 0;
              if (ssid) {
                const prev = seen.get(ssid);
                if (!prev || rssi > prev.rssi) {
                  const item = { ssid, rssi, auth, channel };
                  seen.set(ssid, item);
                }
              }
            }
          }
        }
      }
      index += batch;
    }
    for (const item of seen.values()) detailed.push(item);
    detailed.sort((a, b) => b.rssi - a.rssi);
    return detailed;
  }

  async function scanWifi(username, pop) {
    const detailed = await scanWifiDetailedRaw(username, pop);
    return JSON.stringify(detailed.map((x) => x.ssid));
  }

  async function scanWifiDetailed(username, pop) {
    const detailed = await scanWifiDetailedRaw(username, pop);
    return JSON.stringify(detailed);
  }

  async function pickAndDecodeQrImage() {
    return new Promise((resolve, reject) => {
      const input = document.createElement('input');
      input.type = 'file';
      input.accept = 'image/*';
      input.style.display = 'none';
      document.body.appendChild(input);

      let settled = false;
      const cleanup = () => {
        if (input.parentNode) input.parentNode.removeChild(input);
      };

      input.addEventListener('cancel', () => {
        if (!settled) {
          settled = true;
          cleanup();
          resolve('');
        }
      });

      input.addEventListener('change', async () => {
        if (settled) return;
        settled = true;
        const file = input.files && input.files[0];
        cleanup();
        if (!file) {
          resolve('');
          return;
        }
        try {
          if (typeof window.BarcodeDetector !== 'undefined') {
            const detector = new window.BarcodeDetector({ formats: ['qr_code'] });
            const bitmap = await createImageBitmap(file);
            try {
              const codes = await detector.detect(bitmap);
              if (codes && codes.length > 0 && codes[0].rawValue) {
                resolve(codes[0].rawValue);
                return;
              }
            } finally {
              if (bitmap && typeof bitmap.close === 'function') bitmap.close();
            }
          }
          if (window.ZXing && window.ZXing.BrowserQRCodeReader) {
            const url = URL.createObjectURL(file);
            try {
              const reader = new window.ZXing.BrowserQRCodeReader();
              const res = await reader.decodeFromImageUrl(url);
              if (res && typeof res.getText === 'function') {
                resolve(res.getText());
                return;
              }
            } finally {
              URL.revokeObjectURL(url);
            }
          }
          reject(new Error('Không đọc được mã QR từ ảnh này. Hãy thử chụp rõ khung QR hoặc dán chuỗi JSON/URL từ Terminal.'));
        } catch (err) {
          reject(new Error('Không đọc được mã QR từ ảnh: ' + (err && err.message ? err.message : err)));
        }
      });

      input.click();
    });
  }

  async function sendWifiCredentials(username, pop, ssid, password) {
    await ensureSession(username, pop);
    const setInner = concatBytes(
      pbBytes(1, textEncoder.encode(ssid)),
      pbBytes(2, textEncoder.encode(password || ''))
    );
    const cmdSet = concatBytes(pbVarint(1, 2), pbBytes(12, setInner));
    const respEnc = await sendRaw('prov-config', await state.sec.encrypt(cmdSet));
    const resp = pbDecodeFields(await state.sec.decrypt(respEnc));
    const innerField = pbFirst(resp, 13);
    const status = innerField ? (pbFirst(pbDecodeFields(innerField.bytes), 1)?.value ?? 0) : 0;
    if (status !== 0) throw new Error('ESP32 từ chối thông tin Wi-Fi (status=' + status + ')');
    return true;
  }

  async function applyWifiConfig() {
    if (!state.sec) throw new Error('Phiên bảo mật BLE chưa được thiết lập');
    const cmdApply = concatBytes(pbVarint(1, 4), pbBytes(14, new Uint8Array(0)));
    const respEnc = await sendRaw('prov-config', await state.sec.encrypt(cmdApply));
    const resp = pbDecodeFields(await state.sec.decrypt(respEnc));
    const innerField = pbFirst(resp, 15);
    const status = innerField ? (pbFirst(pbDecodeFields(innerField.bytes), 1)?.value ?? 0) : 0;
    if (status !== 0) throw new Error('ESP32 không thể áp dụng cấu hình Wi-Fi (status=' + status + ')');
    return true;
  }

  async function checkProvisioningStatus() {
    if (!state.sec) throw new Error('Phiên bảo mật BLE chưa được thiết lập');
    for (let attempt = 0; attempt < 25; attempt++) {
      await new Promise((r) => setTimeout(r, 800));
      const cmdStatus = concatBytes(pbVarint(1, 0), pbBytes(10, new Uint8Array(0)));
      const respEnc = await sendRaw('prov-config', await state.sec.encrypt(cmdStatus));
      const resp = pbDecodeFields(await state.sec.decrypt(respEnc));
      const innerField = pbFirst(resp, 11);
      if (!innerField) continue;
      const inner = pbDecodeFields(innerField.bytes);
      const respStatus = pbFirst(inner, 1)?.value ?? 0;
      if (respStatus !== 0) {
        return JSON.stringify({
          state: 'failed',
          message: 'ESP32 trả về lỗi trạng thái (status=' + respStatus + ')',
        });
      }
      // Proto3 omits field 2 when sta_state == 0 (WIFI_STATION_STATE__Connected)!
      const staState = pbFirst(inner, 2)?.value ?? 0;
      if (staState === 0) {
        let ip4Addr = '';
        const connField = pbFirst(inner, 11);
        if (connField && connField.bytes) {
          const connFields = pbDecodeFields(connField.bytes);
          const ipField = pbFirst(connFields, 1);
          if (ipField && ipField.bytes) {
            ip4Addr = textDecoder.decode(ipField.bytes).replace(/\0/g, '').trim();
          }
        }
        return JSON.stringify({
          state: 'connected',
          message: ip4Addr
            ? 'ESP32-C3 đã kết nối Wi-Fi thành công! (IP: ' + ip4Addr + ')'
            : 'ESP32-C3 đã kết nối Wi-Fi thành công!',
        });
      }
      if (staState === 3) {
        const failReason = pbFirst(inner, 10)?.value ?? 0;
        const reasonText =
          failReason === 0
            ? 'Sai mật khẩu Wi-Fi (Auth Error)'
            : failReason === 1
              ? 'Không tìm thấy mạng Wi-Fi (SSID không tồn tại hoặc không phải 2.4GHz)'
              : 'Kết nối Wi-Fi thất bại';
        return JSON.stringify({ state: 'failed', message: reasonText });
      }
    }
    return JSON.stringify({ state: 'timeout', message: 'Hết thời gian chờ ESP32-C3 kết nối Wi-Fi' });
  }

  function getStatus() {
    return JSON.stringify({
      supported: isSupported(),
      connected: Boolean(state.server && state.server.connected),
      deviceName: state.device?.name || '',
      deviceId: state.device?.id || '',
      isEspProv: Boolean(state.endpoints['prov-session']),
      endpoints: Object.keys(state.endpoints),
    });
  }

  const api = {
    isSupported,
    getStatus,
    autoConnectByName,
    requestAndConnect,
    disconnect,
    scanWifi,
    scanWifiDetailed,
    pickAndDecodeQrImage,
    sendWifiCredentials,
    applyWifiConfig,
    checkProvisioningStatus,
    _internal: { EspSecurity2, SRP_G, SRP_N, modPow, bigIntToBytes },
  };

  if (typeof window !== 'undefined') {
    window.espWebBle = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})();
