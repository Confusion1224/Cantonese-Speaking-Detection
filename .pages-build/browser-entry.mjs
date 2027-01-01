import * as ToJyutping from './node_modules/to-jyutping/dist/index.mjs';
import { createBrowserClient } from './browser-client.mjs';

globalThis.ToJyutping = ToJyutping;
try {
    globalThis.CantoneseBrowserClient = createBrowserClient();
} catch (error) {
    globalThis.CantoneseBrowserClient = {
        staticMode: true,
        available: false,
        error: error.message
    };
}
await import('./app.js');
