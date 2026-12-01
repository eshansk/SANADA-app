/**
 * frontend/js/ui/charts.js
 * ========================
 * Benchmark Table and Dynamic SVG Chart Generators.
 * Generates mathematically scaled, proportional K-axis charts from PAPER_BENCHMARKS
 * or /api/stats telemetry, with white-tier styling, 0 dB dashed boundary, and hover tooltips.
 */

import { PAPER_BENCHMARKS, PATH_B_FALLBACK_BENCHMARKS } from '../data/paperBenchmarks.js';

export const ChartHelper = {
    getBenchmarks() {
        return PAPER_BENCHMARKS;
    },

    formatNumber(num, decimals = 2) {
        if (num === null || num === undefined || isNaN(num)) return '—';
        return Number(num).toFixed(decimals);
    },

    renderSisdrRows(rows) {
        const data = (rows && rows.length > 0) ? rows : (PATH_B_FALLBACK_BENCHMARKS?.separationSisdr?.results || PAPER_BENCHMARKS.separationSisdr.orgMixFixed);
        return data.map(row => {
            const val = row.si_sdr_db !== undefined ? row.si_sdr_db : row.sisdrDb;
            const statusBadge = val >= 4.0 ? 'pass' : (val >= 0 ? 'warn' : 'fail');
            
            // Extract or resolve paper baseline comparison delta
            let paperBase = row.paper_baseline_db;
            if (paperBase === undefined) {
                const kVal = Number(row.density_k || row.k);
                const found = PAPER_BENCHMARKS.separationSisdr.orgMixFixed.find(p => p.k === kVal);
                if (found) paperBase = found.sisdrDb;
            }

            let deltaHtml = '';
            if (paperBase !== undefined && paperBase !== null && !isNaN(paperBase)) {
                const delta = val - paperBase;
                const sign = delta >= 0 ? '+' : '';
                deltaHtml = `<span style="display:block; font-size:10px; color:${delta >= 0 ? 'rgba(255,255,255,0.9)' : 'rgba(255,255,255,0.5)'}; font-weight: 500;">(${sign}${delta.toFixed(2)} dB vs Paper)</span>`;
            }

            return `
                <tr>
                    <td><strong>K = ${row.density_k || row.k || '—'}</strong></td>
                    <td>${row.domain || 'Org-Mix Fixed'}</td>
                    <td class="font-mono" style="font-weight: 600;">
                        ${val >= 0 ? '+' : ''}${Number(val).toFixed(2)} dB
                        ${deltaHtml}
                    </td>
                    <td><span class="badge ${statusBadge}">${row.status || (val >= 0 ? 'Usable' : 'Degraded')}</span></td>
                </tr>
            `;
        }).join('');
    },

    renderCountingRows(rows) {
        const data = (rows && rows.length > 0) ? rows : PAPER_BENCHMARKS.counting.results;
        return data.map(row => {
            const paperExact = row.paper_exact_pct !== undefined && row.paper_exact_pct !== null
                ? `${Number(row.paper_exact_pct).toFixed(2)}%`
                : 'Not Tested';
            const exactAcc = Number(row.exact_acc_pct ?? row.exactAccuracyPct).toFixed(2);
            const relaxedAcc = Number(row.relaxed_acc_pct ?? row.plusMinusOneAccuracyPct).toFixed(2);
            return `
            <tr>
                <td><strong>${row.domain || row.corpus}</strong></td>
                <td class="font-mono">${Number(row.mae).toFixed(4)}</td>
                <td class="font-mono">${paperExact}</td>
                <td><span class="badge pass">${exactAcc}%</span></td>
                <td><span class="badge pass">${relaxedAcc}%</span></td>
            </tr>
        `;
        }).join('');
    },

    renderTaggingRows(rows) {
        const data = (rows && rows.length > 0) ? rows : PAPER_BENCHMARKS.tagging.results;
        return data.map(row => {
            const col5 = row.f1_micro !== undefined
                ? Number(row.f1_micro).toFixed(4)
                : Number(row.roc_auc || row.rocAuc).toFixed(4);
            return `
            <tr>
                <td><strong>${row.domain || row.corpus}</strong></td>
                <td>${row.classes || '32 Classes'}</td>
                <td class="font-mono">${Number(row.map_macro || row.mAP).toFixed(4)}</td>
                <td class="font-mono">${Number(row.f1_macro || row.macroF1).toFixed(4)}</td>
                <td class="font-mono">${col5}</td>
            </tr>
        `;
        }).join('');
    },

    /**
     * DYNAMIC CHART 1: Separation SI-SDR vs Density (K)
     * Mathematical proportional K-spacing on X-axis (K = 2 to 9, range = 7)
     * Y-scale: -10 dB to +12 dB (range = 22 dB)
     * Dashed 0 dB failure line labeled in white
     */
    renderSisdrChart(container, rows) {
        if (!container) return;
        const data = (rows && rows.length > 0) ? rows : (PATH_B_FALLBACK_BENCHMARKS?.separationSisdr?.results || PAPER_BENCHMARKS.separationSisdr.orgMixFixed);

        const W = 360;
        const H = 220;
        const padL = 45;
        const padR = 24;
        const padT = 28;
        const padB = 34;

        const plotW = W - padL - padR;
        const plotH = H - padT - padB;

        // Auto-scale Y scale cleanly: -10 dB to +20 dB (no clipping for +15–19 dB Path B models)
        const yMin = -10;
        const yMax = 20;
        const getY = (db) => (H - padB) - ((db - yMin) / (yMax - yMin)) * plotH;

        const zeroY = getY(0);

        // Deduplicate rows by K density to avoid overlapping markers/ticks
        const kMap = new Map();
        data.forEach(d => {
            const k = Number(d.k || d.density_k);
            if (!isNaN(k)) {
                if (!kMap.has(k) || (d.domain && (d.domain.includes('Specialist') || d.domain.includes('Fixed')))) {
                    const db = Number(d.sisdrDb !== undefined ? d.sisdrDb : d.si_sdr_db);
                    kMap.set(k, {
                        k,
                        db,
                        status: d.status || ''
                    });
                }
            }
        });

        // Sort ascending by K
        const uniquePoints = Array.from(kMap.values()).sort((a, b) => a.k - b.k);

        const kMin = uniquePoints.length > 0 ? uniquePoints[0].k : 2;
        const kMax = uniquePoints.length > 0 ? Math.max(uniquePoints[uniquePoints.length - 1].k, 9) : 9;
        const getX = (k) => padL + ((k - kMin) / (kMax - kMin)) * plotW;

        const points = uniquePoints.map(p => ({
            ...p,
            x: getX(p.k),
            y: getY(p.db)
        }));

        const polylinePoints = points.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');

        // Data point markers
        const markersHtml = points.map(p => {
            const labelY = p.db < 0 ? (p.y + 14) : (p.y - 7);
            return `
            <g class="chart-point-group" tabindex="0">
                <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="4.5"
                        fill="${p.db >= 0 ? '#ffffff' : 'rgba(255,255,255,0.45)'}"
                        stroke="#000000" stroke-width="1.5" />
                <text x="${p.x.toFixed(1)}" y="${labelY.toFixed(1)}"
                      text-anchor="middle"
                      fill="#ffffff"
                      font-family="var(--font-mono, monospace)"
                      font-size="8.5"
                      font-weight="600">${p.db >= 0 ? '+' : ''}${p.db.toFixed(1)}</text>
                <title>K = ${p.k}: ${p.db >= 0 ? '+' : ''}${p.db.toFixed(2)} dB (${p.status || (p.db >= 0 ? 'Usable' : 'Degraded')})</title>
            </g>
        `;
        }).join('');

        // X-axis tick labels
        const xTicksHtml = points.map(p => `
            <text x="${p.x.toFixed(1)}" y="${H - 12}" text-anchor="middle"
                  fill="rgba(255,255,255,0.6)" font-family="var(--font-mono, monospace)" font-size="9">K=${p.k}</text>
        `).join('');

        container.innerHTML = `
            <svg class="chart-svg" viewBox="0 0 ${W} ${H}" fill="none" role="img" aria-label="Separation SI-SDR vs Density K line chart">
                <!-- Axes -->
                <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="rgba(255,255,255,0.15)" stroke-width="1"/>
                <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="rgba(255,255,255,0.15)" stroke-width="1"/>

                <!-- Y Axis Labels -->
                <text x="${padL - 6}" y="${getY(20) + 3}" text-anchor="end" fill="rgba(255,255,255,0.45)" font-family="var(--font-mono, monospace)" font-size="8">+20 dB</text>
                <text x="${padL - 6}" y="${getY(10) + 3}" text-anchor="end" fill="rgba(255,255,255,0.45)" font-family="var(--font-mono, monospace)" font-size="8">+10 dB</text>
                <text x="${padL - 6}" y="${zeroY + 3}" text-anchor="end" fill="rgba(255,255,255,0.65)" font-family="var(--font-mono, monospace)" font-size="8" font-weight="600">0 dB</text>
                <text x="${padL - 6}" y="${getY(-10) + 3}" text-anchor="end" fill="rgba(255,255,255,0.45)" font-family="var(--font-mono, monospace)" font-size="8">-10 dB</text>

                <!-- Dashed 0 dB failure line labeled in white -->
                <line x1="${padL}" y1="${zeroY.toFixed(1)}" x2="${W - padR}" y2="${zeroY.toFixed(1)}"
                      stroke="#ffffff" stroke-width="1.2" stroke-dasharray="4 4" stroke-opacity="0.8"/>
                <text x="${W - padR - 4}" y="${(zeroY - 6).toFixed(1)}" text-anchor="end"
                      fill="#ffffff" font-family="var(--font-mono, monospace)" font-size="8.5" font-weight="600" opacity="0.9">0 dB Failure Line</text>

                <!-- Polyline connecting data points -->
                <polyline points="${polylinePoints}" fill="none" stroke="#ffffff" stroke-width="2.2" stroke-linejoin="round"/>

                <!-- Markers & Hover Tooltips -->
                ${markersHtml}

                <!-- X Axis Labels -->
                ${xTicksHtml}
            </svg>
        `;
    },

    /**
     * DYNAMIC CHART 2: Counting Accuracy Bars & MAE Callouts
     * Conformer MSE Exact accuracy (%) & MAE across corpora.
     */
    renderCountingChart(container, rows) {
        if (!container) return;
        const data = (rows && rows.length > 0) ? rows : PAPER_BENCHMARKS.counting.results;

        const W = 360;
        const H = 220;
        const padL = 40;
        const padR = 20;
        const padT = 24;
        const padB = 34;

        const plotH = H - padT - padB;
        const barW = 44;

        const positions = [90, 190, 290];
        const whiteOpacities = ['#ffffff', 'rgba(255,255,255,0.65)', 'rgba(255,255,255,0.3)'];

        const barsHtml = data.slice(0, 3).map((d, i) => {
            const acc = d.exactAccuracyPct || d.exact_acc_pct || 0;
            const barH = (acc / 100) * plotH;
            const x = positions[i] - (barW / 2);
            const y = (H - padB) - barH;
            const color = whiteOpacities[i] || '#ffffff';
            const fullCorpus = d.corpus || d.domain || '';
            const corpusName = d.short_label || fullCorpus.split('(')[0].trim();
            const maeVal = Number(d.mae).toFixed(2);
            const paperSuffix = d.paper_exact_pct != null ? ` | Base Paper ${d.paper_exact_pct}%` : '';

            return `
                <g class="chart-bar-group" tabindex="0">
                    <rect x="${x}" y="${y.toFixed(1)}" width="${barW}" height="${barH.toFixed(1)}"
                          rx="4" fill="${color}" stroke="rgba(255,255,255,0.2)" stroke-width="1"/>
                    <text x="${positions[i]}" y="${(y - 6).toFixed(1)}" text-anchor="middle"
                          fill="#ffffff" font-family="var(--font-mono, monospace)" font-size="9" font-weight="600">${acc.toFixed(1)}%</text>
                    <text x="${positions[i]}" y="${(y + 16 < H - padB - 4) ? (y + 16).toFixed(1) : (y - 18).toFixed(1)}"
                          text-anchor="middle"
                          fill="${i <= 1 ? '#000000' : '#ffffff'}"
                          font-family="var(--font-mono, monospace)"
                          font-size="8" font-weight="600">MAE ${maeVal}</text>
                    <text x="${positions[i]}" y="${H - 12}" text-anchor="middle"
                          fill="rgba(255,255,255,0.7)" font-family="var(--font-mono, monospace)" font-size="10">${corpusName}</text>
                    <title>${fullCorpus}: Exact Acc ${acc}% | MAE ${Number(d.mae).toFixed(4)}${paperSuffix}</title>
                </g>
            `;
        }).join('');

        container.innerHTML = `
            <svg class="chart-svg" viewBox="0 0 ${W} ${H}" fill="none" role="img" aria-label="Counting Performance Decay bar chart">
                <!-- Axes -->
                <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="rgba(255,255,255,0.15)" stroke-width="1"/>
                <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="rgba(255,255,255,0.15)" stroke-width="1"/>

                <!-- Y-Ticks -->
                <text x="${padL - 6}" y="${padT + 4}" text-anchor="end" fill="rgba(255,255,255,0.4)" font-family="var(--font-mono, monospace)" font-size="8">100%</text>
                <text x="${padL - 6}" y="${padT + plotH / 2 + 3}" text-anchor="end" fill="rgba(255,255,255,0.4)" font-family="var(--font-mono, monospace)" font-size="8">50%</text>
                <text x="${padL - 6}" y="${H - padB + 3}" text-anchor="end" fill="rgba(255,255,255,0.4)" font-family="var(--font-mono, monospace)" font-size="8">0%</text>

                <!-- Bars & Tooltips -->
                ${barsHtml}
            </svg>
        `;
    },

    /**
     * DYNAMIC CHART 3: Multi-Label ASL Tagging Grouped Bars
     * mAP, Macro F1, and ROC-AUC by white tier with top legend.
     */
    renderTaggingChart(container, rows) {
        if (!container) return;
        const data = (rows && rows.length > 0) ? rows : PAPER_BENCHMARKS.tagging.results;

        const W = 360;
        const H = 220;
        const padL = 40;
        const padR = 20;
        const padT = 38;
        const padB = 34;

        const plotH = H - padT - padB;
        const barW = 14;
        const groupGap = 95;
        const startX = 75;

        const tiers = [
            { key: 'map', label: 'mAP', fill: '#ffffff' },
            { key: 'f1', label: 'Macro F1', fill: 'rgba(255,255,255,0.65)' },
            { key: 'micro', label: 'Micro F1', fill: 'rgba(255,255,255,0.30)' }
        ];

        // Legend at the top inside chart
        const legendHtml = `
            <g class="chart-legend-svg" aria-hidden="true">
                <rect x="70" y="10" width="10" height="10" rx="2" fill="#ffffff"/>
                <text x="84" y="18" fill="rgba(255,255,255,0.85)" font-family="var(--font-mono, monospace)" font-size="9">mAP</text>

                <rect x="145" y="10" width="10" height="10" rx="2" fill="rgba(255,255,255,0.65)"/>
                <text x="159" y="18" fill="rgba(255,255,255,0.85)" font-family="var(--font-mono, monospace)" font-size="9">Macro F1</text>

                <rect x="235" y="10" width="10" height="10" rx="2" fill="rgba(255,255,255,0.30)"/>
                <text x="249" y="18" fill="rgba(255,255,255,0.85)" font-family="var(--font-mono, monospace)" font-size="9">Micro F1</text>
            </g>
        `;

        const groupsHtml = data.slice(0, 3).map((d, gi) => {
            const center = startX + gi * groupGap;
            const mapVal = d.mAP !== undefined ? d.mAP : d.map_macro;
            const f1Val = d.macroF1 !== undefined ? d.macroF1 : d.f1_macro;
            const microVal = d.f1_micro !== undefined ? d.f1_micro : (d.rocAuc !== undefined ? d.rocAuc : d.roc_auc);

            const values = [mapVal, f1Val, microVal];
            const fullCorpus = d.corpus || d.domain || '';
            const corpusName = d.short_label || fullCorpus.split('(')[0].trim();

            const bars = values.map((val, bi) => {
                const barH = (val / 1.0) * plotH;
                const bx = center + (bi - 1) * (barW + 3) - 7;
                const by = (H - padB) - barH;
                const tier = tiers[bi];

                return `
                    <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW}" height="${barH.toFixed(1)}"
                          rx="2" fill="${tier.fill}" stroke="rgba(255,255,255,0.2)" stroke-width="0.8">
                        <title>${fullCorpus} - ${tier.label}: ${Number(val).toFixed(4)}</title>
                    </rect>
                `;
            }).join('');

            return `
                <g class="chart-group" tabindex="0">
                    ${bars}
                    <text x="${center}" y="${H - 12}" text-anchor="middle"
                          fill="rgba(255,255,255,0.7)" font-family="var(--font-mono, monospace)" font-size="10">${corpusName}</text>
                    <title>${fullCorpus} Tagging: mAP=${Number(mapVal).toFixed(4)}, Macro F1=${Number(f1Val).toFixed(4)}, Micro F1=${Number(microVal).toFixed(4)}</title>
                </g>
            `;
        }).join('');

        container.innerHTML = `
            <svg class="chart-svg" viewBox="0 0 ${W} ${H}" fill="none" role="img" aria-label="Multi-Label ASL Tagging Metrics grouped bar chart">
                <!-- Top Legend -->
                ${legendHtml}

                <!-- Axes -->
                <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="rgba(255,255,255,0.15)" stroke-width="1"/>
                <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="rgba(255,255,255,0.15)" stroke-width="1"/>

                <!-- Y Axis Labels -->
                <text x="${padL - 6}" y="${padT + 4}" text-anchor="end" fill="rgba(255,255,255,0.4)" font-family="var(--font-mono, monospace)" font-size="8">1.0</text>
                <text x="${padL - 6}" y="${padT + plotH / 2 + 3}" text-anchor="end" fill="rgba(255,255,255,0.4)" font-family="var(--font-mono, monospace)" font-size="8">0.5</text>
                <text x="${padL - 6}" y="${H - padB + 3}" text-anchor="end" fill="rgba(255,255,255,0.4)" font-family="var(--font-mono, monospace)" font-size="8">0.0</text>

                <!-- Groups & Tooltips -->
                ${groupsHtml}
            </svg>
        `;
    }
};
