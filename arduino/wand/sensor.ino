const uint32_t SAVE_MAGIC  = 0x57414E44;
const uint32_t SECTOR_SIZE = 4096;
const uint32_t STORE_SIZE  = ((8 + sizeof(Network) + SECTOR_SIZE - 1) / SECTOR_SIZE) * SECTOR_SIZE;

alignas(SECTOR_SIZE) const uint8_t flashStore[STORE_SIZE] = {0};

void readFromFlash(uint32_t offset, void* dest, uint32_t nBytes) {
  const volatile uint8_t* source = flashStore + offset;
  uint8_t* target = (uint8_t*) dest;
  for (uint32_t i = 0; i < nBytes; i++) {
    target[i] = source[i];
  }
}

bool loadWeights() {
  uint32_t header[2];
  readFromFlash(0, header, 8);
  if (header[0] != SAVE_MAGIC || header[1] != sizeof(Network)) {
    return false;
  }
  readFromFlash(8, &net, sizeof(Network));
  return true;
}

bool saveWeights() {
  mbed::FlashIAP flash;
  if (flash.init() != 0) {
    return false;
  }

  uint32_t base = (uint32_t) flashStore;
  uint32_t header[2] = {SAVE_MAGIC, sizeof(Network)};

  bool ok = flash.erase(base, STORE_SIZE) == 0
         && flash.program(&net, base + 8, sizeof(Network)) == 0
         && flash.program(header, base, 8) == 0;

  flash.deinit();
  return ok;
}