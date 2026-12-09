import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ApplicationWindow {
    visible: true
    width: 900
    height: 620
    minimumWidth: 720
    minimumHeight: 520
    title: "e-Nose SPS - Estimasi Tau"

    property string statusText: "Siap menghitung"

    Rectangle {
        anchors.fill: parent
        color: "#111827"

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 24
            spacing: 14

            Text {
                text: "Estimasi waktu respon tau"
                color: "#f8fafc"
                font.pixelSize: 24
                font.bold: true
            }

            Text {
                text: "Masukkan sinyal terurut dan frekuensi cuplik. Tau dihitung saat sinyal mencapai 63.2% dari baseline ke puncak."
                Layout.fillWidth: true
                color: "#94a3b8"
                wrapMode: Text.Wrap
            }

            Text { text: "Sinyal (pisahkan dengan koma)"; color: "#cbd5e1" }

            TextField {
                id: signalInput
                Layout.fillWidth: true
                text: "0,0,0.1,0.4,0.7,1,1"
                placeholderText: "Contoh: 0,0,0.1,0.4,0.7,1,1"
                color: "#0f172a"
                background: Rectangle { radius: 6; color: "#e2e8f0" }
                onTextChanged: signalPlot.requestPaint()
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 12

                Text { text: "Engine"; color: "#cbd5e1" }
                ComboBox {
                    id: engineInput
                    model: ["Python", "Rust"]
                    Layout.preferredWidth: 130
                }
                Text { text: "Frekuensi cuplik fs (Hz)"; color: "#cbd5e1" }
                TextField {
                    id: fsInput
                    text: "10"
                    Layout.preferredWidth: 110
                    validator: DoubleValidator { bottom: 0.0001; top: 1000000 }
                    color: "#0f172a"
                    background: Rectangle { radius: 6; color: "#e2e8f0" }
                }
                Button {
                    text: "Hitung tau"
                    Layout.preferredWidth: 150
                    onClicked: {
                        var fs = Number(fsInput.text)
                        if (!isFinite(fs) || fs <= 0) {
                            statusText = "fs harus lebih besar dari nol"
                            return
                        }
                        var value = backend.estimateTau(signalInput.text, fs, engineInput.currentText)
                        if (!isFinite(value)) {
                            statusText = "Sinyal tidak mencapai 63.2% puncak"
                            resultText.text = "tau: tidak tersedia"
                        } else {
                            statusText = "Perhitungan berhasil"
                            resultText.text = "tau: " + value.toFixed(4) + " s"
                        }
                    }
                }
                Item { Layout.fillWidth: true }
            }

            Rectangle {
                Layout.fillWidth: true
                Layout.fillHeight: true
                radius: 8
                color: "#1e293b"
                border.color: "#334155"

                Canvas {
                    id: signalPlot
                    anchors.fill: parent
                    anchors.margins: 18

                    onPaint: {
                        var ctx = getContext("2d")
                        ctx.reset()
                        ctx.fillStyle = "#1e293b"
                        ctx.fillRect(0, 0, width, height)

                        ctx.strokeStyle = "#475569"
                        ctx.lineWidth = 1
                        for (var y = 0; y <= 4; y++) {
                            var gy = y * height / 4
                            ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(width, gy); ctx.stroke()
                        }

                        var parts = signalInput.text.split(",")
                        var values = []
                        for (var i = 0; i < parts.length; i++) {
                            var v = Number(parts[i].trim())
                            if (isFinite(v)) values.push(v)
                        }
                        if (values.length < 2) return

                        var minV = values[0]
                        var maxV = values[0]
                        for (var j = 1; j < values.length; j++) {
                            minV = Math.min(minV, values[j])
                            maxV = Math.max(maxV, values[j])
                        }
                        var rangeV = maxV - minV
                        if (rangeV === 0) rangeV = 1

                        ctx.strokeStyle = "#22d3ee"
                        ctx.lineWidth = 3
                        ctx.beginPath()
                        for (var k = 0; k < values.length; k++) {
                            var px = k * width / (values.length - 1)
                            var py = height - (values[k] - minV) * height / rangeV
                            if (k === 0) ctx.moveTo(px, py)
                            else ctx.lineTo(px, py)
                        }
                        ctx.stroke()
                    }
                }
            }

            Rectangle {
                Layout.fillWidth: true
                height: 68
                radius: 8
                color: "#0f172a"
                border.color: "#334155"

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 18
                    anchors.rightMargin: 18

                    Text {
                        id: resultText
                        text: "tau: -"
                        color: "#f8fafc"
                        font.pixelSize: 22
                        font.bold: true
                    }
                    Text {
                        text: statusText
                        Layout.fillWidth: true
                        horizontalAlignment: Text.AlignRight
                        color: "#94a3b8"
                    }
                }
            }
        }
    }
}
